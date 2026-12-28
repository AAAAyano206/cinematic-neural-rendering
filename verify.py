from pathlib import Path
import json
required = {'exterior','cabin','underside','calibration','photos','lighting-pair','reflectance'}
def complete(rows):
    bundles = {}
    for vehicle, registration, evidence in rows:
        if not vehicle or not registration:
            continue
        bundles.setdefault((vehicle,registration),set()).update(evidence)
    return [k for k,v in bundles.items() if required.issubset(v)]

def main():
    data = json.loads(Path(__file__).with_name('sample-results.json').read_text())
    mesh = data['artec_buggy']
    assert mesh['vertices']==mesh['finite_vertices']==4482701 and mesh['faces']==8968826
    assert len(mesh['vertex_properties'])==3
    assert data['driveact']['unique_json_files']==1
    pairs = data['icsens']['pairs']
    assert len(pairs)==3
    assert sum(p['body_matches_after_review'] for p in pairs)==71
    for p in pairs:
        assert p['baseline_sign_reversed']['positive_depth']==0
        assert p['published_projection']['positive_depth']==p['body_matches_after_review']
    a={'exterior','cabin','underside'}
    b=required-a
    rows=[('buggy','scan',a),('driveact','markers',{'cabin'}),('icsens','stereo',{'photos','calibration'})]
    assert not complete(rows)
    assert not complete([('A','X',a),('B','X',b)])
    assert not complete([('A','X',a),('A','Y',b)])
    assert complete([('A','X',a),('A','X',b)])==[('A','X')]
    print('71/71 positive, 0/71 reversed. Complete bundles: 0. Synthetic checks passed.')
if __name__=='__main__':
    main()
