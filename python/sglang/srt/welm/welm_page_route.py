import os
import time


def decay_imbalance(backlog, elapsed, half_life):
    shared = min(backlog)
    retention = 2.0 ** (-elapsed / half_life)
    for rank, value in enumerate(backlog):
        backlog[rank] = shared + (value - shared) * retention


class DecodePressure:
    def __init__(self, ranks):
        self.counts = [0.0] * ranks
        self.tokens = [0.0] * ranks

    def adjust(self, scores, requests, elapsed, weight, request_cost):
        retention = 2.0 ** (-elapsed / 3.0)
        for rank, count in enumerate(self.counts):
            keep = min(retention, requests[rank] / count) if count else 0.0
            self.counts[rank] *= keep
            self.tokens[rank] *= keep
        total = sum(self.counts)
        if total < 1:
            return
        mean = sum(self.tokens) / total
        for rank, count in enumerate(self.counts):
            limit = min(4.0, count * 0.75) * request_cost
            extra = weight * (self.tokens[rank] - mean * count) * count / (count + 2)
            scores[rank] += max(-limit, min(limit, extra))

    def record(self, rank, cap):
        if cap is not None and cap > 0:
            self.counts[rank] += 1
            self.tokens[rank] += min(cap, 512)


def patch_controller(module):
    """WELM_DP_PAGE_ROUTE=1: route by exact per-rank prefix coverage.

    Each rank keeps the chained hashes of every WELM_DP_PAGE_GRAN-token block it
    was sent, so a request's cached prefix on each rank is known to block
    precision. The rank with the longest cached prefix wins unless its
    uncached prefill backlog exceeds the cheapest rank's by WELM_DP_PAGE_SLACK.

    With WELM_DP_PAGE_REQUEST_COST > 0, replace the slack cutoffs with a
    continuous score: backlog + weighted uncached length + request cost
    times the number of running and waiting requests on the rank.
    """
    if os.environ.get("WELM_DP_PAGE_ROUTE", "0") != "1":
        return
    controller = module.DataParallelController
    gran = int(os.environ.get("WELM_DP_PAGE_GRAN", "64"))
    slack = int(os.environ.get("WELM_DP_PAGE_SLACK", "4096"))
    max_keys = int(os.environ.get("WELM_DP_PAGE_MAX_KEYS", "4000000"))
    # WELM_DP_PAGE_OWN_BACKLOG=<tok/s>: estimate each rank's prefill backlog
    # from the uncached tokens this router sent it, drained at that rate,
    # instead of the scheduler snapshot (which counts queued requests whose
    # prefix is still being prefilled by an earlier request as uncached).
    drain = float(os.environ.get("WELM_DP_PAGE_OWN_BACKLOG", "0"))
    half_life_ms = int(os.environ.get('WELM_DP_BACKLOG_HALF_MS', '0'))
    if half_life_ms and (not 250 <= half_life_ms <= 60000 or drain <= 0):
        raise ValueError('Invalid backlog half-life or missing backlog drain')
    request_cost = int(os.environ.get("WELM_DP_PAGE_REQUEST_COST", "0"))
    decode_weight = int(os.environ.get('WELM_DP_DECODE_WEIGHT', '0'))
    if not 0 <= decode_weight <= 32 or (decode_weight and not request_cost):
        raise ValueError('Decode pressure requires weighted page routing and weight 0..32')
    queue_cost = int(os.environ.get('WELM_DP_QUEUE_COST', '0'))
    if queue_cost < 0 or (queue_cost and not request_cost):
        raise ValueError('Queue feedback requires weighted page routing and a nonnegative cost')
    hot = os.environ.get('WELM_HOT_CONFIG')
    if queue_cost or hot:
        update_budget = module.DPBudget.update_budget

        def update_with_running(self, loads):
            if not hasattr(self, '_welm_running'):
                self._welm_running = [0] * self.dp_size
            for load in loads:
                if load.timestamp != self.last_timestamp[load.dp_rank]:
                    self._welm_running[load.dp_rank] = load.num_running_reqs
            return update_budget(self, loads)

        module.DPBudget.update_budget = update_with_running
    context_weight = int(os.environ.get('WELM_DP_CONTEXT_PERCENT', '0'))
    miss_weight = float(os.environ.get('WELM_DP_MISS_WEIGHT', '2'))
    if not 0 <= context_weight <= 100 or not 0 < miss_weight <= 10:
        raise ValueError('Invalid page routing weight')
    if request_cost < 0 or (request_cost and drain <= 0):
        raise ValueError("Weighted routing requires nonnegative request cost and positive backlog drain")
    # WELM_DP_PAGE_TOKEN_SLACK: total-token imbalance that overrides prefix
    # ownership (default SGLANG_DP_AFFINITY_SLACK_TOKENS; <0 disables).
    token_slack_env = int(os.environ.get("WELM_DP_PAGE_TOKEN_SLACK", "0"))
    # WELM_DP_PAGE_BAL_HITS=1: on token imbalance, pick the rank with the most
    # cached prefix among those within the token slack of the lightest rank.
    bal_hits = os.environ.get("WELM_DP_PAGE_BAL_HITS", "0") == "1"
    # WELM_DP_PAGE_COLD_N / WELM_DP_PAGE_COLD_TOKEN_SLACK: for the first COLD_N requests after a
    # flush_cache, use this token slack instead (cold burst: prefill-bound, so keeping prefix groups
    # together matters more than total-token balance; <0 disables the token balance there).
    cold_n = int(os.environ.get("WELM_DP_PAGE_COLD_N", "0"))
    cold_slack = int(os.environ.get("WELM_DP_PAGE_COLD_TOKEN_SLACK", "0"))
    original_reset = controller._control_message_with_affinity_reset
    # WELM_DP_PAGE_TRACE=<path>: per-request routing record (time rank branch len hit pref_hit max_hit).
    trace_path = os.environ.get("WELM_DP_PAGE_TRACE")
    trace = open(trace_path, "a", buffering=1) if trace_path else None
    replay_path = os.environ.get('WELM_DP_REPLAY_CAPTURE')

    def apply(settings):
        nonlocal request_cost, drain, context_weight, miss_weight, queue_cost
        request_cost = settings['WELM_DP_PAGE_REQUEST_COST']
        drain = settings['WELM_DP_PAGE_OWN_BACKLOG']
        context_weight = settings['WELM_DP_CONTEXT_PERCENT']
        miss_weight = settings['WELM_DP_MISS_WEIGHT']
        queue_cost = settings['WELM_DP_QUEUE_COST']

    def reset(self, request):
        if type(request).__name__ == "FlushCacheReqInput":
            if hot:
                from .welm_hot import reload_config
                reload_config('controller', apply)
                self._welm_feedback_logged = False
            self._welm_page_sets = None
            if decode_weight:
                self._welm_decode_pressure = None
            if request_cost:
                self._welm_page_backlog = None
            self._welm_page_since_flush = 0
            if trace is not None:
                trace.write(f"{time.monotonic():.3f} FLUSH\n")
        return original_reset(self, request)

    def route(self, request):
        if self.maybe_external_dp_rank_routing(request):
            return
        ids = request.input_ids
        length = len(ids)
        budget = self.dp_budget
        ranks = budget.dp_size
        sets = getattr(self, "_welm_page_sets", None)
        if sets is None:
            sets = self._welm_page_sets = [set() for _ in range(ranks)]
        chain = []
        h = 0
        for start in range(0, length - length % gran, gran):
            h = hash((h, tuple(ids[start:start + gran])))
            chain.append(h)
        hits = [0] * ranks
        for rank in range(ranks):
            s = sets[rank]
            k = 0
            for key in chain:
                if key not in s:
                    break
                k += 1
            hits[rank] = k * gran
        if drain > 0:
            now = time.monotonic()
            own = getattr(self, "_welm_page_backlog", None)
            if own is None:
                own = self._welm_page_backlog = [0.0] * ranks
                self._welm_page_t = now
            elapsed = now - self._welm_page_t
            dec = drain * elapsed
            self._welm_page_t = now
            for rank in range(ranks):
                own[rank] = max(0.0, own[rank] - dec)
            if half_life_ms and elapsed > 0:
                decay_imbalance(own, elapsed * 1000, half_life_ms)
                if not getattr(self, '_welm_decay_logged', False):
                    module.logger.info('WeLM backlog decay active half_ms=%d', half_life_ms)
                    self._welm_decay_logged = True
            backlog = own
        else:
            backlog = budget.waiting_uncached
        costs = [backlog[rank] + length - hits[rank] for rank in range(ranks)]
        preferred = min(range(ranks), key=lambda r: (-hits[r], costs[r], budget.total_tokens[r]))
        best = min(range(ranks), key=lambda r: (costs[r], budget.total_tokens[r], budget.total_requests[r]))
        least = min(range(ranks), key=lambda r: (budget.total_tokens[r], budget.total_requests[r]))
        token_slack = token_slack_env or module.envs.SGLANG_DP_AFFINITY_SLACK_TOKENS.get()
        since = getattr(self, "_welm_page_since_flush", 0)
        self._welm_page_since_flush = since + 1
        if since < cold_n and cold_slack:
            token_slack = cold_slack
        if request_cost:
            work = [length - hit for hit in hits]
            if context_weight:
                work = [miss * (1 + context_weight * ((length + hit) / 28000 - 1) / 100)
                        for miss, hit in zip(work, hits)]
            scores = [backlog[rank] + miss_weight * work[rank] + request_cost * budget.total_requests[rank]
                      for rank in range(ranks)]
            if decode_weight:
                pressure = getattr(self, '_welm_decode_pressure', None)
                if pressure is None:
                    pressure = self._welm_decode_pressure = DecodePressure(ranks)
                pressure.adjust(scores, budget.total_requests, elapsed, decode_weight, request_cost)
            if queue_cost and all(budget.last_timestamp):
                waiting = [max(0, total - running) for total, running in
                           zip(budget.total_requests, budget._welm_running)]
                if max(waiting) != min(waiting):
                    if not getattr(self, '_welm_feedback_logged', False):
                        module.logger.info('WeLM DP queue feedback active cost=%d waiting=%s', queue_cost, waiting)
                        self._welm_feedback_logged = True
                    for rank in range(ranks):
                        scores[rank] += queue_cost * waiting[rank]
            target = min(range(ranks), key=lambda rank: (scores[rank], budget.total_tokens[rank]))
            if decode_weight:
                cap = getattr(getattr(request, 'sampling_params', None), 'max_new_tokens', None)
                pressure.record(target, cap)
                if cap and not getattr(self, '_welm_decode_logged', False):
                    module.logger.info('WeLM decode pressure active weight=%d', decode_weight)
                    self._welm_decode_logged = True
            branch = int(target != preferred)
        elif costs[preferred] - costs[best] > slack:
            target, branch = best, 1
        elif token_slack > 0 and budget.total_tokens[preferred] - budget.total_tokens[least] > token_slack:
            branch = 2
            if bal_hits:
                floor = budget.total_tokens[least] + token_slack
                target = min((r for r in range(ranks) if budget.total_tokens[r] <= floor),
                             key=lambda r: (-hits[r], costs[r], budget.total_tokens[r]))
            else:
                target = least
        else:
            target, branch = preferred, 0
        budget.waiting_uncached[target] = costs[target]
        if drain > 0:
            backlog[target] += work[target] if request_cost else length - hits[target]
        budget.total_requests[target] += 1
        budget.total_tokens[target] += length
        if sum(len(s) for s in sets) > max_keys:
            for s in sets:
                s.clear()
        sets[target].update(chain)
        stats = getattr(self, "_welm_page_stats", None)
        if stats is None:
            stats = self._welm_page_stats = [0, 0, 0, [0, 0, 0], [0, 0, 0]]
        stats[0] += 1
        stats[1] += hits[target]
        stats[2] += length
        stats[3][branch] += 1
        stats[4][branch] += hits[preferred] - hits[target]
        if stats[0] % 500 == 0:
            module.logger.info("WeLM page routing: requests=%d est_hit=%.3f backlog=%s "
                               "branches(pref/cost/tokens)=%s lost_hit_tokens=%s",
                               stats[0], stats[1] / max(1, stats[2]), [int(b) for b in backlog],
                               stats[3], stats[4])
        if trace is not None:
            trace.write(f"{time.monotonic():.3f} {target} {branch} {length} {hits[target]} {hits[preferred]} {max(hits)}\n")
        if replay_path and str(request.rid).startswith('welmtrace-'):
            if not hasattr(self, '_welm_replay'):
                self._welm_replay = open(replay_path, 'x', buffering=1)
            self._welm_replay.write(f'{time.monotonic_ns()} {target} {request.rid} {length} {hits[target]}\n')
        module.sock_send(self.workers[target], request)

    controller.prefix_affinity_scheduler = route
    controller._control_message_with_affinity_reset = reset
    module.logger.info("WELM_DP_PAGE_ROUTE: gran=%d slack=%d own_backlog_drain=%g request_cost=%d context=%d miss=%g",
                       gran, slack, drain, request_cost, context_weight, miss_weight)
