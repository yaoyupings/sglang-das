import functools
import os
import time


def queue_pressure(waiting, step, token_unit):
    count = len(waiting)
    if not token_unit or not count:
        return max(0, count - 2) // step
    pending = sum(max(1, request.seqlen - request.num_matched_prefix_tokens) for request in waiting)
    demand = min(2 * count * token_unit, pending)
    return max(0, (count - 4) * token_unit + demand) // (2 * step * token_unit)


def patch_scheduler(module):
    if os.environ.get("WELM_ADAPTIVE_PDI", "0") != "1":
        return
    scheduler = module.Scheduler
    if getattr(scheduler, "_welm_adaptive_pdi", False):
        return
    threshold = int(os.environ.get("WELM_PDI_SHORT_TOKENS", "512"))
    # WELM_PDI_PER_TOKENS>0: decode rounds after a prefill scale with its size,
    # ceil(tokens / per_tokens), clamped to [short_interval, WELM_PDI_MAX].
    per_tokens = int(os.environ.get("WELM_PDI_PER_TOKENS", "0"))
    target_running = int(os.environ.get("WELM_PDI_TARGET_RUNNING", "0"))
    max_interval = int(os.environ.get("WELM_PDI_MAX", "8"))
    short_interval = int(os.environ.get("WELM_PDI_SHORT_INTERVAL", "0"))
    queue_step = int(os.environ.get('WELM_PDI_QUEUE_STEP', '0'))
    token_unit = int(os.environ.get('WELM_PDI_QUEUE_TOKENS', '0'))
    age_passes = int(os.environ.get('WELM_PDI_AGE_PASSES', '0'))
    trace = os.environ.get('SGLANG_PFX_TRACE') == '1'
    if age_passes < 0 or (age_passes and not (target_running and queue_step)):
        raise ValueError('Age feedback requires load-aware queue scheduling')
    queue_cap = os.environ.get('WELM_PDI_QUEUE_CAP') == '1'
    protect_decode = os.environ.get('WELM_PDI_PROTECT_DECODE') == '1'
    carry = os.environ.get('WELM_PDI_CARRY') == '1'
    load_floor = int(os.environ.get('WELM_PDI_LOAD_FLOOR', '0'))
    attention_percent = int(os.environ.get('WELM_PDI_ATTN_PERCENT', '0'))
    load_percent = int(os.environ.get('WELM_PDI_LOAD_PERCENT', '100'))
    if not 0 <= attention_percent <= 100 or not 0 <= load_percent <= 150:
        raise ValueError('Invalid adaptive PDI cost weights')
    if queue_step < 0 or load_floor < 0 or token_unit < 0:
        raise ValueError('Queue step and load floor must be nonnegative')
    if threshold < 1 or short_interval < 0:
        raise ValueError("Adaptive PDI requires positive token threshold and nonnegative interval")
    if target_running < 0 or (target_running and (per_tokens <= 0 or max_interval < short_interval)):
        raise ValueError("Load-aware PDI requires a positive token budget and ordered interval limits")
    original = scheduler._arm_prefill_decode_interval
    if os.environ.get('WELM_HOT_CONFIG'):
        from .welm_hot import reload_config
        flush = scheduler.flush_cache

        @functools.wraps(flush)
        def flush_and_reload(self, *args, **kwargs):
            def apply(settings):
                nonlocal per_tokens, max_interval, queue_step
                limit = settings['MAXPF']
                if limit > int(os.environ['MAXPF']) or settings['WELM_PDI_MAX'] < short_interval:
                    raise ValueError('Hot scheduling limits outside startup bounds')
                self.max_prefill_tokens = limit
                self._prefill_decode_interval_remaining = 0
                self._welm_pdi_credit = 0
                per_tokens = settings['WELM_PDI_PER_TOKENS']
                max_interval = settings['WELM_PDI_MAX']
                queue_step = settings['WELM_PDI_QUEUE_STEP']

            success = flush(self, *args, **kwargs)
            if success:
                reload_config('scheduler', apply)
            return success

        scheduler.flush_cache = flush_and_reload

    @functools.wraps(original)
    def arm(self, batch):
        original(self, batch)
        if batch is None or self.require_mlp_sync or not batch.forward_mode.is_extend():
            return
        tokens = batch.extend_num_tokens
        if tokens is None:
            return
        if per_tokens > 0:
            interval = -(-tokens // per_tokens)
            if target_running:
                stats = batch.prefill_stats
                if stats is None:
                    return
                if trace and self.tp_group.rank_in_group == 0:
                    now = time.perf_counter()
                    for request in batch.reqs[:stats.num_new_seqs]:
                        if getattr(request, '_welm_admission_logged', False):
                            continue
                        request._welm_admission_logged = True
                        entered = getattr(request.time_stats, 'wait_queue_entry_time', 0)
                        module.logger.info('WeLM admission wait_ms=%.2f passes=%d first=%d hit=%d length=%d',
                                           (now - entered) * 1000 if entered else -1,
                                           getattr(request, '_welm_wait_passes', 0),
                                           getattr(request, '_welm_first_hit', -1),
                                           len(request.prefix_indices), len(request.origin_input_ids))
                load = max(load_floor, stats.num_running_reqs.total)
                weighted_load = max(0, 100 * target_running + (load - target_running) * load_percent)
                work = stats.log_input_tokens
                if attention_percent and batch.extend_lens is not None and batch.prefix_lens is not None:
                    count = stats.num_new_seqs
                    pairs = zip(batch.extend_lens[:count], batch.prefix_lens[:count])
                    attention = sum(query * (query + 2 * prefix) for query, prefix in pairs)
                    work += (attention - work * 28672) * attention_percent // 2867200
                budget = 100 * per_tokens * target_running
                interval = -(-(work * weighted_load) // budget)
                if carry:
                    cost = work * weighted_load
                    if short_interval * budget < cost < max_interval * budget:
                        cost -= getattr(self, '_welm_pdi_credit', 0)
                        interval = -(-cost // budget)
                        self._welm_pdi_credit = interval * budget - cost
                        if not getattr(self, '_welm_carry_logged', False):
                            self._welm_carry_logged = True
                            print('WeLM PDI carry active', interval, flush=True)
                    else:
                        self._welm_pdi_credit = 0
                if queue_step:
                    pressure = queue_pressure(self.waiting_queue, queue_step, token_unit)
                    limit = max_interval
                    if queue_cap and pressure and interval >= max_interval:
                        limit -= 1
                        if not getattr(self, '_welm_queue_cap_logged', False):
                            self._welm_queue_cap_logged = True
                            print('WeLM PDI queue cap active', max_interval, limit, flush=True)
                    if protect_decode and pressure and interval >= max_interval and 2 * stats.num_running_reqs.total >= 3 * target_running:
                        pressure -= 1
                        if not getattr(self, '_welm_protect_logged', False):
                            self._welm_protect_logged = True
                            print('WeLM PDI decode protection active', stats.num_running_reqs.total, flush=True)
                    interval = min(interval, limit) - min(pressure, interval // 4)
                    if (age_passes and interval > short_interval and load <= target_running
                            and any(getattr(request, '_welm_wait_passes', 0) >= age_passes
                                    for request in self.waiting_queue)):
                        interval -= 1
                        if not getattr(self, '_welm_age_logged', False):
                            self._welm_age_logged = True
                            print('WeLM PDI age feedback applied', age_passes, flush=True)
            self._prefill_decode_interval_remaining = min(
                max_interval, max(short_interval, interval))
            return
        self._prefill_decode_interval_remaining = (
            short_interval if tokens <= threshold else self.prefill_decode_interval
        )

    scheduler._arm_prefill_decode_interval = arm
    scheduler._welm_adaptive_pdi = True
    scheduler._welm_pdi_short_tokens = threshold
    scheduler._welm_pdi_short_interval = short_interval
    if age_passes:
        print('WeLM PDI age feedback enabled', age_passes, flush=True)
    if token_unit:
        print('WeLM token pressure active', token_unit, flush=True)
    if per_tokens > 0:
        module.logger.info("WeLM adaptive PDI: tokens_per_step=%d target_running=%d limits=[%d, %d] queue_step=%d load_floor=%d",
                           per_tokens, target_running, short_interval, max_interval, queue_step, load_floor)
    else:
        module.logger.info("WeLM adaptive PDI: <=%d batch tokens use %d decode steps; larger batches use configured PDI",
                           threshold, short_interval)
