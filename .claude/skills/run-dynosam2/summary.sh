#!/usr/bin/env bash
# Generate report.html/metrics.json for runs and print one headline line each.
#   summary.sh NAME [NAME...]       (runs under results/claude_runs/)
CONTAINER=${CONTAINER:-dyno_sam}
for name in "$@"; do
  docker exec "$CONTAINER" bash -c "
    source /home/user/dev_ws/install/setup.bash; unset DISPLAY; cd /tmp
    d=/root/results/claude_runs/$name
    python3 -m dynosam_utils.evaluation.report \$d >/dev/null 2>&1 || { echo '$name: report failed'; exit 0; }
    python3 - \$d <<'EOF'
import json, sys, os, re
d = sys.argv[1]; name = os.path.basename(d)
log = open(os.path.join(d, 'dynosam.log'), errors='ignore').read()
fails = log.count('RANSAC failed for VO'); solved = log.count('Solved VO')
clean = 'finished cleanly' in log
for prefix, r in sorted(json.load(open(os.path.join(d, 'metrics.json'))).items()):
    v = r.get('vo', {})
    if not v: print(f'{name:28s} {prefix:18s} no camera metrics'); continue
    t, rot, rt = v['ape_translation'], v['ape_rotation'], v['rpe_translation']
    rme = [o['motions_L']['ape_translation']['mean'] for o in r.get('objects', {}).values() if 'motions_L' in o]
    objs = r.get('objects', {})
    rme_s = f'{sum(rme)/len(rme):.3f}' if rme else ('n/a (no object GT)' if objs and not any(o.get('ground_truth', True) for o in objs.values()) else '-')
    print(f'{name:28s} {prefix:18s} APEt rmse {t[\"rmse\"]:7.3f} max {t[\"max\"]:7.3f} | APEr rmse {rot[\"rmse\"]:6.2f} | RPEt rmse {rt[\"rmse\"]:.4f} max {rt[\"max\"]:.3f} | RME {rme_s} | VO fail {fails}/{solved+fails} | {\"clean\" if clean else \"NOT CLEAN\"}')
EOF"
done
