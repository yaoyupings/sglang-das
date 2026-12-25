import os


def prefix_leaders(waiting_queue, block, chain):
    groups = {}
    for request in waiting_queue:
        if request.output_ids or getattr(request, '_ih_t0', None) is not None:
            continue
        depth = (len(request.prefix_indices) + 4096 + block - 1) // block
        if depth * block > len(request.origin_input_ids):
            continue
        key = (request.extra_key, request.cache_salt, depth, chain(request)[depth - 1])
        groups.setdefault(key, []).append(request)
    return {min(group, key=lambda request: (-request._welm_wait_passes,
                                            len(request.origin_input_ids))).rid
            for group in groups.values() if len(group) > 1}


def patch_policy(module):
    mode = os.environ.get("WELM_SHORTEST_EXTEND", "0")
    if mode not in ("1", "aged_lpm"):
        return
    policy = module.SchedulePolicy
    if getattr(policy, "_welm_shortest_extend", False):
        return
    max_wait_passes = int(os.environ.get("WELM_SHORTEST_EXTEND_MAX_WAIT", "8"))
    age_bonus = int(os.environ.get('WELM_LPM_AGE_BONUS', '0'))
    length_percent = int(os.environ.get('WELM_LPM_LENGTH_PERCENT', '0'))
    trace = os.environ.get('SGLANG_PFX_TRACE') == '1'
    unlock = os.environ.get('WELM_PREFIX_UNLOCK') == '1'
    logged = False
    if not 0 <= length_percent <= 100:
        raise ValueError('Invalid length weight')
    if age_bonus < 0:
        raise ValueError('LPM age bonus must be nonnegative')
    if max_wait_passes < 1:
        raise ValueError("Shortest extend requires a positive maximum wait count")

    active = None
    if os.environ.get('WELM_HOT_CONFIG'):
        from .welm_hot import active

    def sort_by_remaining(waiting_queue, temporary_deprioritized):
        nonlocal max_wait_passes, age_bonus, logged
        if active:
            max_wait_passes = active['WELM_SHORTEST_EXTEND_MAX_WAIT']
            age_bonus = active['WELM_LPM_AGE_BONUS']
        for request in waiting_queue:
            request._welm_wait_passes = getattr(request, "_welm_wait_passes", 0) + 1
            if trace and request._welm_wait_passes == 1:
                request._welm_first_hit = len(request.prefix_indices)

        leaders = None
        if unlock and mode == 'aged_lpm' and len(waiting_queue) > 1:
            from sglang.srt.managers.scheduler import _INFLIGHT_BLK, _pfx_chain
            if _INFLIGHT_BLK > 0:
                leaders = prefix_leaders(waiting_queue, _INFLIGHT_BLK, _pfx_chain)
                if leaders and not logged:
                    module.logger.info('WeLM shared prefix leader active')
                    logged = True

        def priority(request):
            waited = request._welm_wait_passes
            aged = waited >= max_wait_passes
            if mode == "aged_lpm":
                penalty = len(request.origin_input_ids) * length_percent // 100 if length_percent else 0
                if leaders and not aged and request.rid in leaders:
                    penalty -= 2 * age_bonus
                return (not aged, -waited if aged else 0,
                        request.rid in temporary_deprioritized,
                        penalty - request.num_matched_prefix_tokens - age_bonus * waited)
            remaining = max(0, len(request.origin_input_ids) + len(request.output_ids)
                            - len(request.prefix_indices))
            return (not aged, -waited if aged else 0,
                    request.rid in temporary_deprioritized, remaining)

        waiting_queue.sort(key=priority)

    policy._sort_by_longest_prefix = staticmethod(sort_by_remaining)
    policy._welm_shortest_extend = True
    if length_percent:
        module.logger.info('WeLM length priority active percent=%d', length_percent)
    module.logger.info("WeLM queue ordering: %s, aging threshold %d passes", mode, max_wait_passes)
