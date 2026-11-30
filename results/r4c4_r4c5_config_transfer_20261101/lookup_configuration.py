"""Inspect the frozen replay policy. Does not control hardware or guarantee state preparation."""
from pathlib import Path
import argparse,json
P=Path(__file__).resolve().parent
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--energy-scale',type=float,required=True);a.add_argument('--same-read-voltage',action='store_true');args=a.parse_args()
    f=json.loads((P/'frozen_policy.json').read_text());key='prepared_scale_selector' if args.same_read_voltage else 'scale_selector'
    choices=[r for r in f[key] if abs(r['energy_scale']-args.energy_scale)<1e-10]
    if not choices:a.error('Only tested energy scales 0.01, 0.03, 0.1, 0.3, 1, 3 are supported; interpolation/extrapolation is unvalidated.')
    mode=choices[0]['method'];bank=json.loads((P/'source_bank.json').read_text())
    print(json.dumps(dict(energy_scale=args.energy_scale,mode=mode,shared_gain=f['global_gain'],reference_sigma_uA=bank['reference_sigma_uA'],
        validation_records=bank['bank'][mode]['validation'],test_records=bank['bank'][mode]['test'],
        status='Frozen retrospective replay configuration. Reproducing this distribution on demand requires independent physical preparation trials.'),indent=2,ensure_ascii=False))

if __name__=='__main__':main()
