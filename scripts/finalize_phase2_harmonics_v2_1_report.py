"""Add label-blind missingness/reuse notes and seal the delivered artifact manifest."""
import json
import pandas as pd
from generate_phase2_harmonics_v2_1_frozen import OUT,ROOT,sha,dump,verify_freeze


def main():
    freeze=verify_freeze()
    validation=json.loads((OUT/'final_verification.json').read_text())
    assert validation['all_passed']
    marker='\n## Missingness and verification\n'
    path=OUT/'AVAILABILITY_REPORT.md'
    text=path.read_text(encoding='utf-8').split(marker)[0].rstrip()+marker+'\n'
    text+='| Partition | Event | Missing aggregate depth | Geometry unstable | Independent support inadequate | Identity unresolved |\n'
    text+='|---|---|---:|---:|---:|---:|\n'
    for partition in ['train','validation']:
        table=pd.read_parquet(OUT/(partition+'_measurements.parquet'))
        for event in ['primary','secondary']:
            absent=table[table[event+'_depth'].isna()]
            status=absent[event+'_geometry_status'].fillna('')
            counts=[int(status.str.contains(s,regex=False).sum()) for s in ['geometry_unstable','insufficient_independent_support','unresolved_event_identity']]
            text+=f'| {partition} | {event} | {len(absent)} | {counts[0]} | {counts[1]} | {counts[2]} |\n'
    text+='\nReason counts overlap because a row can fail several gates. Missing-depth totals also include scientific input failures. All NaNs and detailed reasons are retained.\n\n'
    text+='Three training hosts had insufficient quality-zero cadences (nine harmonic rows); two had no supported preprocessing block (six rows). Validation had no input failures. Runtime failures and supplemental-coverage failures were zero in both partitions.\n\n'
    text+='Forty-seven training hosts (141 rows) were reused after exact input and contract verification. Four other prototype hosts were recomputed because their supplied-period floating-point values were not bitwise equal; no period was changed to permit reuse. Validation reuse was disabled.\n\n'
    text+='All 32 focused tests passed. Final structural checks passed for host/row completeness, exact periods, shared group assignments, disjoint fitting/excluded blocks, three-block support, missing-value reasons and bitwise-equal reused results. Existing split/v1 policy hashes and all 35 assessed artifacts remain unchanged. See `final_verification.json` and `focused_tests.txt`.\n\n'
    text+='The embedded configuration retains its original proposed-status text to preserve its exact committed bytes. The new `freeze/measurement_freeze.json` is the authoritative frozen-status record.\n'
    path.write_text(text,encoding='utf-8')
    copied=[]
    for name in ['scripts/generate_phase2_harmonics_v2_1_frozen.py','scripts/verify_phase2_harmonics_v2_1_generation.py',
                 'scripts/finalize_phase2_harmonics_v2_1_report.py','tests/test_phase2_harmonics_v2_1_generation.py']:
        dest=OUT/'generation_code'/name;dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes((ROOT/name).read_bytes());copied.append(dest)
    assert sha(OUT/'generation_code/scripts/generate_phase2_harmonics_v2_1_frozen.py')==freeze['generation_code_sha256']
    manifest=json.loads((OUT/'artifact_hashes.json').read_text())
    for p in [path,OUT/'final_verification.json',*copied]:manifest[str(p.relative_to(OUT))]=sha(p)
    dump(OUT/'artifact_hashes.json',manifest)
    assert all(sha(OUT/name)==h for name,h in manifest.items())
    print(json.dumps({name:manifest[name] for name in ['train_measurements.parquet','validation_measurements.parquet','freeze/measurement_freeze.json'] if name in manifest},indent=2))
    print('All delivered hashes verified:',len(manifest))


if __name__=='__main__':main()
