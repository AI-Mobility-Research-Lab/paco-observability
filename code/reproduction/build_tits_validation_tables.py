#!/usr/bin/env python3
"""Generate the visibility-model check numbers (Supplementary Section S11) from two aggregates.

Inputs are the summaries written by code/simulation/compute_raycast_visibility.py (beam-level
ray casting on the PACO trajectories) and code/simulation/validate_rule_on_v2x_dataset.py
(measured onboard returns in a public vehicle-infrastructure dataset). Outputs:
  tits_validation_results.tex     macros used in the main text and the supplement
  tits_validation_tables.tex      tables of Supplementary Section S11
  tits_validation_provenance.json input hashes and the macro values
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

SENSOR = 'os1_128'      # nominal beam table of the roadside unit used in this study
K = 5                   # returns needed for an object to count as visible


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def f3(x):
    return f'{x:.3f}'


def ci(pair):
    return f'{pair[0]:.3f}--{pair[1]:.3f}'


def signed(x):
    return ('$+$' if x >= 0 else '$-$') + f'{abs(x):.3f}'


def signed_ci(pair):
    return signed(pair[0]) + ' to ' + signed(pair[1])


def table(caption, label, headers, rows, spec, colsep=None, size=r'\small'):
    return '\n'.join([r'\begin{table}[htbp]', r'\centering' + size + (r'\setlength{\tabcolsep}{' + colsep + '}' if colsep else ''),
                      r'\caption{' + caption + r'}\label{' + label + '}',
                      r'\begin{tabular}{@{}' + spec + r'@{}}', r'\toprule', ' & '.join(headers) + r' \\', r'\midrule',
                      *[(row if isinstance(row, str) else ' & '.join(map(str, row)) + r' \\') for row in rows],
                      r'\bottomrule', r'\end{tabular}', r'\end{table}', ''])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--raycast', required=True, type=Path, help='raycast_validation.json')
    p.add_argument('--dataset', required=True, type=Path, help='dataset_validation_v2x-real_all.json')
    p.add_argument('--pilot', type=Path, help='optional dataset_validation_v2x-seq-spd_example.json')
    p.add_argument('--out-dir', required=True, type=Path)
    a = p.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    ray, data = json.loads(a.raycast.read_text()), json.loads(a.dataset.read_text())
    inputs = {a.raycast.name: sha(a.raycast), a.dataset.name: sha(a.dataset)}
    m = {}

    # ---- Beam-level ray casting on the PACO trajectories -------------------------------------
    scene, partner = ray['scene_wide'], ray['ego_conflict_partner']
    s360, p360 = scene['all']['360'], partner['all']['360']
    # The comparison must run on the cohorts of the main analysis.
    assert scene['all']['n'] == 566880 and partner['all']['n'] == 185592
    assert f3(s360['planar_rule']) == '0.616' and f3(s360['vertical_check']) == '0.826'
    assert f3(p360['planar_rule']) == '0.931'
    for block in (s360, p360):
        for e in block['raycast'].values():
            for c in ('planar_rule_vs_raycast', 'vertical_check_vs_raycast'):
                assert sum(e[c][q] for q in ('tp', 'fp', 'fn', 'tn')) in (scene['all']['n'], partner['all']['n'])

    def interval(block, key):
        e = block['intervals_95'][key + '|360']
        return e['observability'], e['remaining_for_infrastructure'], e['remaining_ci95']

    names = [('planar_rule', 'Planar occlusion shadows'), ('vertical_check', 'Vertical line-of-sight check'),
             (f'raycast|{SENSOR}|A|k>={K}', 'Ray cast, 128 beams, all boxes block (main model)'),
             (f'raycast|{SENSOR}|B|k>={K}', 'Ray cast, 128 beams, cars and trucks block'),
             (f'raycast|hdl_32e|A|k>={K}', 'Ray cast, 32 beams, all boxes block'),
             (f'raycast|vlp_16|A|k>={K}', 'Ray cast, 16 beams, all boxes block')]
    rows = []
    for key, label in names:
        so, sr, sc = interval(scene, key)
        po, pr, pc = interval(partner, key)
        rows.append([label, f3(so), f3(sr), ci(sc), f3(po), f3(pr), ci(pc)])
    t_ray = table(
        'Onboard $360^\\circ$ observability on the PACO trajectories under three visibility models. The ray cast counts an '
        f'object as visible when at least {K} beams of a nominal beam table reach its recorded 3D box. Scene-wide values use the '
        '$800$-frame, $60$-pose sample ($566{,}880$ road-user observations); conflict-partner values use the '
        '$185{,}592$ ordered ego--partner frames. Intervals are $95$\\% circular moving-block bootstrap intervals.',
        'tab:s_raycast',
        ['Visibility model', '$O_U$', r'$\Delta O_{\rm infra}$', '$95$\\% interval', '$O_U$', r'$\Delta O_{\rm infra}$', '$95$\\% interval'],
        rows, 'lrrrrrr', colsep='4pt')
    # Put the two group headings above the column headings.
    t_ray = t_ray.replace(r'\toprule', r'\toprule' + '\n' + r' & \multicolumn{3}{c}{Scene-wide} & \multicolumn{3}{c}{Ego conflict partner} \\'
                          + '\n' + r'\cmidrule(lr){2-4}\cmidrule(l){5-7}', 1)

    ref = f'{SENSOR}|A|k>={K}'
    agree = []
    for label, block in (('Scene-wide', scene['all']), ('Ego conflict partner', partner['all'])):
        for fov in ('120', '360'):
            e = block[fov]['raycast'][ref]
            for c, n in (('planar_rule_vs_raycast', 'Planar angular shadow'), ('vertical_check_vs_raycast', 'Vertical check')):
                x = e[c]
                agree.append([label, f'${fov}^\\circ$', n, f3(x['precision']), f3(x['recall']), f3(x['specificity']), f3(x['kappa'])])
    t_agree = table(
        'Agreement of the two analytical rules with the beam-level ray cast ($128$ beams, all boxes block, at least '
        f'{K} returns) on the same objects. Precision is the share of rule-visible objects that the ray cast also reaches; '
        'recall is the share of ray-cast-visible objects that the rule labels visible.',
        'tab:s_raycast_agree', ['Cohort', 'Coverage', 'Rule', 'Precision', 'Recall', 'Specificity', "Cohen's $\\kappa$"],
        agree, 'lllrrrr')

    so, sr, sc = interval(scene, f'raycast|{SENSOR}|A|k>={K}')
    po, pr, pc = interval(partner, f'raycast|{SENSOR}|A|k>={K}')
    m.update(RayScene=f3(so), RaySceneInfra=f3(sr), RaySceneInfraCI=ci(sc), RaySceneInfraPct=f'{100 * sr:.1f}',
             RayPartner=f3(po), RayPartnerInfra=f3(pr), RayPartnerInfraCI=ci(pc), RayPartnerInfraPct=f'{100 * pr:.1f}')
    vs, vp = interval(scene, 'vertical_check'), interval(partner, 'vertical_check')
    m.update(VerticalSceneInfra=f3(vs[1]), VerticalSceneInfraPct=f'{100 * vs[1]:.1f}', VerticalPartnerInfra=f3(vp[1]))
    m['RaySceneVehicleInfra'] = f3(interval(scene, f'raycast|{SENSOR}|B|k>={K}')[1])
    m['RaySceneSparseInfra'] = f3(interval(scene, f'raycast|vlp_16|A|k>={K}')[1])
    m['RaySceneMidInfra'] = f3(interval(scene, f'raycast|hdl_32e|A|k>={K}')[1])
    x = s360['raycast'][ref]
    m.update(RayPlanarPrecision=f3(x['planar_rule_vs_raycast']['precision']), RayPlanarRecall=f3(x['planar_rule_vs_raycast']['recall']),
             RayPlanarKappa=f'{x["planar_rule_vs_raycast"]["kappa"]:.2f}', RayVerticalKappa=f'{x["vertical_check_vs_raycast"]["kappa"]:.2f}',
             RayVerticalPrecision=f3(x['vertical_check_vs_raycast']['precision']), RayVerticalRecall=f3(x['vertical_check_vs_raycast']['recall']))
    m['RaySceneNarrow'] = f3(scene['all']['120']['raycast'][ref]['observability'])
    m['RayPartnerNarrow'] = f3(partner['all']['120']['raycast'][ref]['observability'])
    for cls in ('car', 'truck', 'pedestrian', 'bicycle'):
        e = scene['by_class'][cls]['360']
        m['RayClass' + cls.capitalize()] = f3(e['raycast'][ref]['observability'])
        m['PlanarClass' + cls.capitalize()] = f3(e['planar_rule'])

    # ---- Measured onboard returns in the public dataset --------------------------------------
    res = data['results']
    assert data['dataset']['name'] == 'v2x-real' and set(data['splits']) == {'train', 'val', 'test'}
    assert all(s['dataset']['frames_skipped_after_read_errors'] == 0 for s in data['splits'].values())
    assert len({s['provenance']['script_sha256'] for s in data['splits'].values()} | {data['provenance']['script_sha256']}) == 1
    skipped = sum(s['dataset'].get('scenarios_without_roadside_unit_skipped', 0) for s in data['splits'].values())
    iv = res['intervals_95']
    model_names = [('planar_rule', 'Planar angular shadow', 'planar_rule'), ('vertical_check', 'Vertical check', 'vertical_check'),
                   ('raycast_all_blockers', 'Ray cast, all boxes block', f'raycast_all_blockers_k>={K}'),
                   ('raycast_vehicle_blockers', 'Ray cast, cars and trucks block', f'raycast_vehicle_blockers_k>={K}')]
    rows = []
    for cap in (35, 50, 75):
        v = res['rule_versus_measured_by_label_source'][f'roadside_labelled|fov360|range<={cap}|k>={K}']
        e = iv[f'roadside_labelled|fov360|range<={cap}']
        assert all(sum(v[n][q] for q in ('tp', 'fp', 'fn', 'tn')) == v['n'] for n, _, _ in model_names)
        mk = e[f'measured_k>={K}']
        assert abs(mk['visible'] - v['measured_visible']) < 1e-12
        if rows:
            rows.append(r'\addlinespace')
        rows.append(r'\multicolumn{8}{@{}l}{\emph{Within ' + f"{cap}~m of the vehicle LiDAR ({v['n']:,} boxes)" + r'}} \\')
        rows.append([f'Measured ($\\ge{K}$ returns)', f3(mk['visible']), ci(mk['ci95']), '--', '--', '--', '--', '--'])
        for key, label, ikey in model_names:
            x, y = v[key], e[ikey]
            assert abs(y['visible'] - x['predicted_visible']) < 1e-12
            rows.append([label, f3(y['visible']), ci(y['ci95']), signed(y['minus_measured']) + ' (' + signed_ci(y['minus_measured_ci95']) + ')',
                         f3(x['precision']), f3(x['recall']), f3(x['specificity']), f3(x['kappa'])])
    t_meas = table(
        'Predicted versus measured onboard visibility for the roadside-labeled reference boxes of V2X-Real ($360^\\circ$ coverage, '
        f'range measured from the vehicle LiDAR). An object is measured visible when at least {K} returns of the vehicle LiDAR fall '
        'inside its reference box. '
        'Intervals are $95$\\% percentile intervals from resampling whole scenarios. Specificity is the share of measured-hidden '
        'objects that a model labels hidden; Prec.\\ and Spec.\\ abbreviate precision and specificity.',
        'tab:s_measured',
        ['Source', 'Visible', '$95$\\% interval', 'Minus measured (interval)', 'Prec.', 'Recall', 'Spec.', '$\\kappa$'],
        rows, 'lrrrrrrr', colsep='4pt', size=r'\footnotesize')

    src = res['rule_versus_measured_by_label_source']
    pooled = res['rule_versus_measured'][f'fov360|range<=35|k>={K}']
    groups = [('All reference boxes', pooled), ('Labeled from a roadside unit', src[f'roadside_labelled|fov360|range<=35|k>={K}']),
              ('Labeled from the ego vehicle', src[f'labelled_for_ego|fov360|range<=35|k>={K}']),
              ('Not labeled from the ego vehicle', src[f'not_labelled_for_ego|fov360|range<=35|k>={K}']),
              ('Roadside-labeled, not ego-labeled', src[f'roadside_labelled_not_for_ego|fov360|range<=35|k>={K}'])]
    t_src = table(
        'Measured and predicted $360^\\circ$ onboard visibility within $35$~m of the vehicle LiDAR in V2X-Real, by the agent whose '
        'annotation supplied the reference box. Boxes labeled from the ego vehicle are visible almost by construction. In the last '
        'column only cars and trucks block rays.',
        'tab:s_measured_source', ['Reference boxes', 'Boxes', 'Measured', 'Planar', 'Vertical', 'Ray cast', 'Ray cast (veh.)'],
        [[n, f"{g['n']:,}", f3(g['measured_visible']), f3(g['planar_rule']['predicted_visible']), f3(g['vertical_check']['predicted_visible']),
          f3(g['raycast_all_blockers']['predicted_visible']), f3(g['raycast_vehicle_blockers']['predicted_visible'])] for n, g in groups],
        'lrrrrrr', colsep='4pt')

    rows = [[k.replace('-', '--'), f"{b['n']:,}", f3(b['measured_k>=1']), f3(b['measured_k>=5']), f3(b['measured_k>=10']),
             f3(b['planar_rule']), f3(b['vertical_check']), f3(b['raycast_all_blockers_k>=5'])]
            for k, b in res['visible_fraction_by_range_360'].items()]
    t_range = table(
        'Measured and predicted $360^\\circ$ onboard visibility by distance from the vehicle LiDAR in V2X-Real (all reference '
        'boxes). The predicted columns apply no range cap.',
        'tab:s_measured_range',
        ['Range', 'Boxes', 'Measured $\\ge1$', 'Measured $\\ge5$', 'Measured $\\ge10$', 'Planar', 'Vertical', 'Ray cast'],
        rows, 'lrrrrrrr')

    att = res['attribution_scene']
    a5, a1 = att[f'k>={K}|cap=35'], att['k>=1|cap=35']
    for e in (a5, a1):
        for view in ('measured', 'planar_rule_with_measured_infrastructure', 'planar_rule_infrastructure_assumed_complete'):
            assert abs(sum(e[view].values()) - 1.0) < 1e-9

    def arow(label, e):
        return [label, f3(e['baseline_120']), f3(e['onboard_gain_360']), f3(e['infrastructure_complementary']), f3(e['missed_by_all'])]

    rows = [arow(f'Measured onboard and roadside returns ($\\ge{K}$)', a5['measured']),
            arow(f'Planar shadows onboard, measured roadside returns ($\\ge{K}$)', a5['planar_rule_with_measured_infrastructure']),
            arow('Planar shadows onboard, roadside coverage assumed complete', a5['planar_rule_infrastructure_assumed_complete']),
            r'\addlinespace',
            arow('Measured onboard and roadside returns ($\\ge1$)', a1['measured'])]
    t_att = table(
        f"Four-part attribution of the V2X-Real reference boxes within $50$~m of a roadside LiDAR ({a5['n']:,} boxes, onboard range cap "
        '$35$~m, $120^\\circ$ baseline and $360^\\circ$ changed onboard coverage). The third row applies the assumption of the main '
        'analysis that the roadside view covers the whole reference. Columns give the baseline onboard share, the onboard gain, the '
        'infrastructure-complementary share, and the share missed by all views.',
        'tab:s_measured_attribution',
        ['Onboard and roadside views', 'Baseline', 'Gain', 'Infra.-compl.', 'Missed'],
        rows, 'lrrrr')

    v35 = src[f'roadside_labelled|fov360|range<=35|k>={K}']
    e35 = iv['roadside_labelled|fov360|range<=35']
    ego, other = src[f'labelled_for_ego|fov360|range<=35|k>={K}'], src[f'not_labelled_for_ego|fov360|range<=35|k>={K}']

    def pct(x):
        return f'{100 * x:.1f}'

    def pci(pair):
        return f'{100 * pair[0]:.1f}--{100 * pair[1]:.1f}'

    m.update(VrealScenarios=str(res['n_scenarios']), VrealScenariosSkipped=str(skipped), VrealFrames=f"{res['n_frames']:,}",
             VrealBoxes=f"{res['n_boxes']:,}", VrealBoxesNear=f"{v35['n']:,}", VrealBoxesNearAll=f"{pooled['n']:,}",
             VrealAllMeasuredPct=pct(pooled['measured_visible']), VrealAllPlanarPct=pct(pooled['planar_rule']['predicted_visible']),
             VrealAllVerticalPct=pct(pooled['vertical_check']['predicted_visible']),
             VrealAllRayPct=pct(pooled['raycast_all_blockers']['predicted_visible']),
             VrealEgoSharePct=pct(ego['n'] / pooled['n']), VrealEgoMeasuredPct=pct(ego['measured_visible']),
             VrealEgoPlanarPct=pct(ego['planar_rule']['predicted_visible']),
             VrealOtherMeasuredPct=pct(other['measured_visible']), VrealOtherPlanarPct=pct(other['planar_rule']['predicted_visible']),
             VrealOtherVerticalPct=pct(other['vertical_check']['predicted_visible']),
             VrealOtherRayPct=pct(other['raycast_all_blockers']['predicted_visible']),
             VrealVerticalGapPts=f"{abs(100 * e35['vertical_check']['minus_measured']):.1f}",
             VrealRayGapPts=f"{abs(100 * e35[f'raycast_all_blockers_k>={K}']['minus_measured']):.1f}",
             VrealSensorHeight=f"{res['sensor_height_m']['median']:.2f}",
             VrealMeasuredPct=pct(v35['measured_visible']), VrealMeasuredCI=pci(e35[f'measured_k>={K}']['ci95']),
             VrealPlanarPct=pct(v35['planar_rule']['predicted_visible']), VrealPlanarCI=pci(e35['planar_rule']['ci95']),
             VrealVerticalPct=pct(v35['vertical_check']['predicted_visible']), VrealVerticalCI=pci(e35['vertical_check']['ci95']),
             VrealRayPct=pct(v35['raycast_all_blockers']['predicted_visible']),
             VrealRayCI=pci(e35[f'raycast_all_blockers_k>={K}']['ci95']),
             VrealPlanarGapPts=f"{abs(100 * e35['planar_rule']['minus_measured']):.1f}",
             VrealPlanarGapCI='--'.join(f'{abs(100 * x):.1f}' for x in sorted(e35['planar_rule']['minus_measured_ci95'], key=abs)),
             VrealPlanarPrecision=f3(v35['planar_rule']['precision']), VrealPlanarRecall=f3(v35['planar_rule']['recall']),
             VrealPlanarKappa=f"{v35['planar_rule']['kappa']:.2f}", VrealVerticalKappa=f"{v35['vertical_check']['kappa']:.2f}",
             VrealRayKappa=f"{v35['raycast_all_blockers']['kappa']:.2f}",
             # rounded up, so that "kappa <= value" holds for every model
             VrealMaxKappa=f"{math.ceil(100 * max(v35[n]['kappa'] for n, _, _ in model_names)) / 100:.2f}",
             VrealHiddenPct=pct(1 - v35['measured_visible']),
             VrealPlanarSpecificityPct=pct(v35['planar_rule']['specificity']),
             VrealVerticalSpecificityPct=pct(v35['vertical_check']['specificity']),
             VrealRaySpecificityPct=pct(v35['raycast_all_blockers']['specificity']),
             VrealAttributionBoxes=f"{a5['n']:,}", VrealInfraCoveragePct=pct(a5['infrastructure_measured_coverage']),
             VrealInfraCoverageOnePct=pct(a1['infrastructure_measured_coverage']),
             VrealMissedPct=pct(a5['measured']['missed_by_all']), VrealMissedOnePct=pct(a1['measured']['missed_by_all']),
             VrealMeasuredInfraPct=pct(a5['measured']['infrastructure_complementary']),
             VrealRuleInfraPct=pct(a5['planar_rule_infrastructure_assumed_complete']['infrastructure_complementary']))
    # Conditions that the text built on these macros relies on.
    assert e35['planar_rule']['minus_measured_ci95'][1] < 0                 # the planar rule under-predicts
    assert e35['vertical_check']['minus_measured'] > 0                      # the vertical check over-predicts
    assert abs(e35['vertical_check']['minus_measured']) < abs(e35['planar_rule']['minus_measured'])
    assert other['vertical_check']['predicted_visible'] > other['measured_visible'] + 0.10
    assert ego['measured_visible'] > 0.99
    bins = res['visible_fraction_by_range_360']
    m.update(VrealMeasuredMidPct=pct(bins['35-50 m']['measured_k>=5']), VrealMeasuredFarPct=pct(bins['50-75 m']['measured_k>=5']))
    al = res['alignment_checks']
    m.update(VrealSelfAlignedPct=pct(al['self_labelled_with_5_or_more_ego_returns']),
             VrealRoadsideAlignedPct=pct(al['roadside_labelled_with_more_than_5_roadside_returns']))
    for cls in ('car', 'truck', 'pedestrian', 'bicycle'):
        m['VrealBoxes' + cls.capitalize()] = f"{res['boxes_by_class'][cls]:,}"

    if a.pilot:
        pilot = json.loads(a.pilot.read_text())
        inputs[a.pilot.name] = sha(a.pilot)
        pv = pilot['results']['rule_versus_measured'][f'fov360|range<=35|k>={K}']
        m.update(PilotFrames=str(pilot['results']['n_frames']), PilotBoxesNear=f"{pv['n']:,}",
                 PilotMeasuredPct=pct(pv['measured_visible']), PilotPlanarPct=pct(pv['planar_rule']['predicted_visible']),
                 PilotVerticalPct=pct(pv['vertical_check']['predicted_visible']),
                 PilotRayPct=pct(pv['raycast_all_blockers']['predicted_visible']))

    head = '% Generated by code/reproduction/build_tits_validation_tables.py; do not edit numbers manually.\n'
    (a.out_dir / 'tits_validation_results.tex').write_text(
        head + ''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in m.items()))
    (a.out_dir / 'tits_validation_tables.tex').write_text(head + '\n'.join([t_ray, t_agree, t_meas, t_src, t_range, t_att]))
    (a.out_dir / 'tits_validation_provenance.json').write_text(json.dumps({
        'input_sha256': inputs,
        'raycast_script_sha256': ray['provenance']['script_sha256'],
        'dataset_script_sha256': data['provenance']['script_sha256'],
        'dataset_inventories': {k: s['dataset']['inventory'] for k, s in data['splits'].items()},
        'macro_values': m, 'script_sha256': sha(__file__)}, indent=2) + '\n')
    print(json.dumps(m, indent=1))


if __name__ == '__main__':
    main()
