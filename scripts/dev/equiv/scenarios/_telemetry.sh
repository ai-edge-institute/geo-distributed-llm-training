# shellcheck shell=bash
# Telemetry contract v2.1 (P5, P7.3; docs/telemetry.md) for Q5, Q5c and E6 (sourced after the scenario's base
# settings; not a scenario itself). Clients keep the scenario's SCN_CLIENT_ARGS (--enable_stats_upload) and
# get --run_name <tag>; every PS gets --enable_stats_upload --run_name <tag> when the ref's PS accepts it.
# Environment (run.sh records these in run.env, so the driver in tmux sees them):
#   GDLT_INFLUX_BUCKET  bucket (default gdlt_refactor_test, the scratch bucket; gdlt_backbone for the runs that
#                       feed the dashboards; influx_tool.py refuses *_synth buckets)
#   GDLT_RUN_TAG        run tag (default equiv_<scenario>_<UTC yyyymmddTHHMMSS>); written to <out>/run_tag,
#                       which checks.py telemetry reads
#   GDLT_SITES          site tag per client rank, space separated (e.g. "osu utaustin umich"); the PS takes
#                       GDLT_PS_SITE, else the first entry. Unset: no GDLT_SITE, the site tag is the hostname.

tel_tag() { if [[ -s "$OUT/run_tag" ]]; then cat "$OUT/run_tag"; else echo "${GDLT_RUN_TAG:-equiv_${SCENARIO,,}}"; fi; }
tel_site_of() { local -a s; read -r -a s <<< "${GDLT_SITES:-}"; echo "${s[$1]:-}"; }
tel_ps_site() { local -a s; read -r -a s <<< "${GDLT_SITES:-}"; echo "${GDLT_PS_SITE:-${s[0]:-}}"; }
tel_ps_has_stats() { grep -q -- "--enable_stats_upload" "$WT/server/parameter_server.py" 2>/dev/null; }
tel_client_has_run_name() { grep -q -- "run_name: Optional" "$(gdlt_client_file)" 2>/dev/null; }

# wrap the command builders in effect when this file is sourced (lib.sh defaults or the scenario's own)
eval "tel_base_ps_cmd() $(declare -f scn_ps_cmd | tail -n +2)"
eval "tel_base_client_cmd() $(declare -f scn_client_cmd | tail -n +2)"

scn_ps_cmd() {
    local c site
    c=$(tel_base_ps_cmd "$@")
    tel_ps_has_stats && c+=" --enable_stats_upload --run_name $(tel_tag)"
    site=$(tel_ps_site)
    [[ -n "$site" ]] && c="env GDLT_SITE=$site $c"
    echo "$c"
}

scn_client_cmd() {
    local r=$1 c site
    c=$(tel_base_client_cmd "$@")
    tel_client_has_run_name && c+=" --run_name $(tel_tag)"
    site=$(tel_site_of "$r")
    [[ -n "$site" ]] && c="env GDLT_SITE=$site $c"
    echo "$c"
}

# call from scn_launch_env (driver shell, before the PS starts)
tel_launch_env() {
    local e
    [[ -s "$OUT/run_tag" ]] || echo "${GDLT_RUN_TAG:-equiv_${SCENARIO,,}_$(date -u +%Y%m%dT%H%M%S)}" > "$OUT/run_tag"
    e=$(CUDA_VISIBLE_DEVICES="" "$GDLT_PY" "$H/influx_tool.py" env) || return 1
    eval "$e"
    gdlt_log "telemetry: bucket $GDLT_INFLUX_BUCKET, run tag $(cat "$OUT/run_tag"), sites '${GDLT_SITES:-<hostname>}'"
}
