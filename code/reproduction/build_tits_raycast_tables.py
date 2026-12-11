#!/usr/bin/env python3
"""Generate the main-model (beam-level ray cast) numbers of the manuscript from three aggregates.

Inputs are written by code/simulation/compute_raycast_objectives.py and compute_raycast_supplement.py:
  raycast_objectives.json          stage summarize: all information objectives on the full record,
                                   block-bootstrap intervals, breakdowns, and the planar values beside them
  raycast_sample_sensitivity.json  stage sweep: grid objectives on the 800-frame sample, one setting changed
  raycast_supplement.json          recorded-vehicle viewpoints, field of view, detector score, road-user class,
                                   crossing-time selection, pose exclusions and additional temporal cohorts
Outputs:
  tits_raycast_results.tex             macros used in the main text and the supplement
  tits_raycast_attribution_table.tex   body of Table III of the main manuscript
  tits_raycast_tables.tex              supplementary tables, one command per table
  tits_raycast_provenance.json         input hashes, checks, and the macro values
The script refuses inputs whose internal checks failed, and it asserts every qualitative statement
that the text makes about these numbers (ordering of the objectives, direction of each sensitivity).
"""
import argparse
import hashlib
import json
from pathlib import Path

ORDER = ['scene', 'nearby', 'conflict_zone', 'third_party_both', 'third_party_any', 'ego_partner', 'temporal_partner']
ROW = {'scene': 'Scene-wide', 'nearby': 'Nearby', 'conflict_zone': 'Conflict zone',
       'third_party_both': 'Third-party conflict: both', 'third_party_any': 'Third-party conflict: at least one',
       'ego_partner': 'Ego conflict partner', 'temporal_partner': 'Temporal conflict partner (2 s)'}
FIELDS = ('baseline', 'upgrade', 'onboard_recoverable', 'infrastructure_complementary')
SWEEP_ROWS = [('reference', r'Reference: $128$ beams, $n_{\min}=5$, $35$~m, $h_s=1.8$~m'), ('beams_at_least_1', r'$n_{\min}=1$'),
              ('beams_at_least_3', r'$n_{\min}=3$'), ('beams_at_least_10', r'$n_{\min}=10$'),
              ('beams_at_least_20', r'$n_{\min}=20$'), ('range_50m', r'Range $50$~m'), ('range_75m', r'Range $75$~m'),
              ('sensor_height_1p5m', r'Sensor height $1.5$~m'), ('sensor_height_2p1m', r'Sensor height $2.1$~m'),
              ('beams_32', r'$32$ beams'), ('beams_16', r'$16$ beams')]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def f3(x):
    return f'{x:.3f}'


def pct(x):
    return f'{100 * x:.1f}'


def ci(pair):
    return f'{pair[0]:.3f}--{pair[1]:.3f}'


def bracket(pair):
    return f'[{pair[0]:.3f}, {pair[1]:.3f}]'


def table(caption, label, headers, rows, spec, colsep=None, size=r'\small'):
    return '\n'.join([r'\begin{table}[htbp]', r'\centering' + size + (r'\setlength{\tabcolsep}{' + colsep + '}' if colsep else ''),
                      r'\caption{' + caption + r'}\label{' + label + '}',
                      r'\begin{tabular}{@{}' + spec + r'@{}}', r'\toprule', ' & '.join(headers) + r' \\', r'\midrule',
                      *[(row if isinstance(row, str) else ' & '.join(map(str, row)) + r' \\') for row in rows],
                      r'\bottomrule', r'\end{tabular}', r'\end{table}'])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--objectives', required=True, type=Path, help='raycast_objectives.json')
    p.add_argument('--sweep', required=True, type=Path, help='raycast_sample_sensitivity.json')
    p.add_argument('--supplement', required=True, type=Path, help='raycast_supplement.json')
    p.add_argument('--out-dir', required=True, type=Path)
    a = p.parse_args()
    obj, sweep, sup = json.loads(a.objectives.read_text()), json.loads(a.sweep.read_text()), json.loads(a.supplement.read_text())

    # ---- refuse inputs that did not pass their own checks ----------------------------------
    c = obj['checks']
    assert obj['coverage']['full_record'] and obj['coverage']['ego_partner_and_temporal_complete']
    assert c['nested_lost_units_raycast'] == 0 and c['monotone_scopes']
    assert c['planar_partner_frames_match_main_analysis'] and c['planar_temporal_samples_match_main_analysis']
    assert all(c['planar_grid_columns_identical_to_main_analysis'].values())
    assert obj['settings']['visible_if_beams_at_least'] == 5 and obj['settings']['range_m'] == 35.0
    assert obj['provenance']['script_sha256'] == sweep['provenance']['script_sha256'], 'summary and sweep come from different script versions'
    assert obj['provenance']['raycast_module_sha256'] == sweep['provenance']['raycast_module_sha256']
    assert obj['provenance']['tracks_sha256'] == sweep['provenance']['tracks_sha256']
    assert all(v is True for k, v in sup['checks'].items() if k != 'vehicle_egos_lost_baseline_observations'), sup['checks']
    assert sup['checks']['vehicle_egos_lost_baseline_observations'] == 0
    assert all(sup['settings'][k] == obj['settings'][k] for k in sup['settings']), 'supplementary analyses use other ray-cast settings'
    assert sup['provenance']['raycast_module_sha256'] == obj['provenance']['raycast_module_sha256']
    assert sup['provenance']['tracks_sha256'] == obj['provenance']['tracks_sha256']
    cmp_ = obj['comparison']
    assert list(cmp_) == ORDER
    ray = {k: cmp_[k]['raycast'] for k in ORDER}
    planar = {k: cmp_[k]['planar_main_analysis'] for k in ORDER}
    det = obj['ego_partner_details']
    for k in ORDER:
        r = ray[k]
        assert abs(r['baseline'] + r['onboard_recoverable'] - r['upgrade']) < 1e-9
        assert abs(r['upgrade'] + r['infrastructure_complementary'] - 1) < 1e-9
        for f in FIELDS:
            lo, hi = r['ci95_' + f]
            assert lo <= r[f] <= hi, (k, f)

    m = {}

    def frac(name, value, percent=True):
        m[name] = f3(value)
        if percent:
            m[name + 'Pct'] = pct(value)

    # ---- headline objectives ---------------------------------------------------------------
    for key, name in (('scene', 'Scene'), ('ego_partner', 'Partner'), ('temporal_partner', 'Temporal')):
        r = ray[key]
        frac(f'Rc{name}Base', r['baseline']); frac(f'Rc{name}Upgrade', r['upgrade'])
        frac(f'Rc{name}Gain', r['onboard_recoverable']); frac(f'Rc{name}Infra', r['infrastructure_complementary'])
        m[f'Rc{name}InfraCI'] = ci(r['ci95_infrastructure_complementary'])
        m[f'Rc{name}UpgradeCI'] = ci(r['ci95_upgrade'])
    for key, name in (('third_party_both', 'ThirdBoth'), ('third_party_any', 'ThirdAny'), ('nearby', 'Nearby'), ('conflict_zone', 'Zone')):
        frac(f'Rc{name}Infra', ray[key]['infrastructure_complementary'])
    frac('RcSceneInfraFirst', 1 - ray['scene']['baseline'], False)
    frac('RcPartnerInfraFirst', 1 - ray['ego_partner']['baseline'], False)
    two = det['temporal_horizons']['2']
    assert abs(two['estimate']['upgrade'] - ray['temporal_partner']['upgrade']) < 1e-12
    m['RcTemporalUnavailableBase'] = f"{two['mean_unavailable_s']['baseline']:.2f}"
    m['RcTemporalUnavailableUpgrade'] = f"{two['mean_unavailable_s']['upgrade']:.2f}"
    for h, name in (('1', 'One'), ('3', 'Three')):
        frac(f'RcTemporalInfra{name}', det['temporal_horizons'][h]['estimate']['infrastructure_complementary'], False)

    # ---- what the text says about planar versus ray cast -----------------------------------
    infra_r = {k: ray[k]['infrastructure_complementary'] for k in ORDER}
    infra_p = {k: planar[k]['infrastructure_complementary'] for k in ORDER}
    factor = {k: infra_p[k] / infra_r[k] for k in ORDER}
    assert all(v > 1.5 for v in factor.values()), 'text: every planar fraction is clearly larger than the ray-cast one'
    m['RcPlanarFactorMin'], m['RcPlanarFactorMax'] = f'{min(factor.values()):.1f}', f'{max(factor.values()):.1f}'
    rank = lambda d, drop=(): [k for k in sorted(d, key=d.get, reverse=True) if k not in drop]
    near_tie = ('nearby', 'temporal_partner')
    assert rank(infra_r, near_tie) == rank(infra_p, near_tie), 'text: ordering of the objectives is the same under both models'
    assert rank(infra_r) != rank(infra_p), 'text: the nearby and temporal objectives swap places'
    assert rank(infra_r)[0] == 'third_party_both' and rank(infra_r)[-1] == 'ego_partner'
    assert infra_r['temporal_partner'] > infra_r['ego_partner'] and infra_p['temporal_partner'] > infra_p['ego_partner']
    assert ray['temporal_partner']['ci95_infrastructure_complementary'][0] > ray['ego_partner']['ci95_infrastructure_complementary'][1], \
        'text: the temporal fraction exceeds the instantaneous one beyond the intervals'
    for k in ORDER:
        assert ray[k]['baseline'] > planar[k]['baseline'] and ray[k]['upgrade'] > planar[k]['upgrade']

    # ---- ego conflict-partner breakdowns ---------------------------------------------------
    sub = det['candidate_subsets']
    st = sub['all_candidates']['status_fractions']
    assert abs(st['fov_360']['visible'] - ray['ego_partner']['upgrade']) < 1e-12 and st['fov_360']['out_of_fov'] == 0
    frac('RcPartnerBaseOutFov', st['fov_120']['out_of_fov'], False)
    frac('RcPartnerBaseNotReached', st['fov_120']['not_reached'], False)
    frac('RcPartnerUpgradeNotReached', st['fov_360']['not_reached'], False)
    frac('RcPartnerUpgradeOutRange', st['fov_360']['out_of_range'], False)
    assert st['fov_120']['out_of_fov'] > 10 * st['fov_120']['not_reached'], 'text: the baseline gap is mainly angular'
    moving, cpa = sub['both_moving_at_least_0p3_mps'], sub['cpa_within_3s_and_1p5m']
    frac('RcPartnerInfraMoving', moving['estimate']['infrastructure_complementary'], False)
    frac('RcPartnerInfraCpa', cpa['estimate']['infrastructure_complementary'], False)
    assert min(moving['estimate']['infrastructure_complementary'], cpa['estimate']['infrastructure_complementary']) > infra_r['ego_partner']
    spread = det['window_variation']['range']
    for key, name in (('ego_partner_infrastructure_complementary', 'RcPartnerInfraWin'), ('ego_partner_baseline', 'RcPartnerBaseWin'),
                      ('temporal_partner_infrastructure_complementary', 'RcTemporalInfraWin')):
        for stat in ('min', 'median', 'max'):
            frac(name + stat.capitalize(), spread[key][stat], False)
    thr = det['beam_threshold_sensitivity']
    assert abs(thr['5']['ego_partner']['upgrade'] - ray['ego_partner']['upgrade']) < 1e-12
    for kk, name in (('1', 'One'), ('20', 'Twenty')):
        frac(f'RcPartnerInfraK{name}', 1 - thr[kk]['ego_partner']['upgrade'], False)

    # ---- sample sweep ----------------------------------------------------------------------
    v = {name: sweep['variants'][name]['objectives'] for name, _ in SWEEP_ROWS}
    ref = v['reference']
    s_inf = lambda name, task='scene': v[name][task]['infrastructure_complementary']
    assert abs(s_inf('reference') - infra_r['scene']) < 0.02, 'the 800-frame sample is close to the full record'
    frac('RcSampleSceneInfra', s_inf('reference'), False)
    for name, macro in (('beams_at_least_1', 'KOne'), ('beams_at_least_3', 'KThree'), ('beams_at_least_10', 'KTen'), ('beams_at_least_20', 'KTwenty'),
                        ('range_50m', 'RangeFifty'), ('range_75m', 'RangeSeventyFive'), ('sensor_height_1p5m', 'Low'), ('sensor_height_2p1m', 'High'),
                        ('beams_32', 'Mid'), ('beams_16', 'Sparse')):
        frac('RcSampleSceneInfra' + macro, s_inf(name), False)
    assert s_inf('beams_at_least_1') < s_inf('beams_at_least_3') < s_inf('reference') < s_inf('beams_at_least_10') < s_inf('beams_at_least_20')
    assert s_inf('range_75m') <= s_inf('range_50m') < s_inf('reference')
    assert s_inf('sensor_height_2p1m') < s_inf('reference') < s_inf('sensor_height_1p5m')
    assert s_inf('reference') < s_inf('beams_32') < s_inf('beams_16')
    assert max(s_inf(name) for name, _ in SWEEP_ROWS) < infra_p['scene'], 'text: no setting moves the fraction as far as planar shadows do'
    frac('RcSampleSceneUpgrade', ref['scene']['upgrade'], False)
    frac('RcSampleSceneUpgradeRangeFifty', v['range_50m']['scene']['upgrade'], False)

    # ---- supplementary analyses -------------------------------------------------------------
    smp = sup['sample']
    fov_sweep = smp['field_of_view']['values']
    assert abs(fov_sweep['120']['scene'] - ref['scene']['baseline']) < 1e-12 and abs(fov_sweep['360']['scene'] - ref['scene']['upgrade']) < 1e-12, \
        'field-of-view sweep and setting sweep disagree on the reference configuration'
    frac('RcFovSixty', fov_sweep['60']['scene'], False); frac('RcFovFull', fov_sweep['360']['scene'], False)
    cls = smp['road_user_class']['values']
    for c in cls:
        frac('RcClass' + c.capitalize(), cls[c]['upgrade'], False)
        frac('RcPlanarClass' + c.capitalize(), cls[c]['planar']['upgrade'], False)
    assert max(cls, key=lambda c: cls[c]['upgrade']) == 'truck', 'text: trucks are the most observable class with the ray cast'
    class_range = lambda values: max(values) - min(values)
    assert class_range([v['upgrade'] for v in cls.values()]) < class_range([v['planar']['upgrade'] for v in cls.values()]), \
        'text: class differences are smaller with the ray cast'
    sc = smp['score_threshold']['values']
    frac('RcScoreHighUpgrade', sc['0.90']['upgrade'], False); frac('RcScoreHighAccepted', sc['0.90']['infrastructure_accepted'], False)
    veh = sup['recorded_vehicle_viewpoints']['subsets']
    for key, name in (('all', 'All'), ('inbound_within28m', 'Inbound')):
        frac(f'RcVehicle{name}Base', veh[key]['raycast']['baseline'], False); frac(f'RcVehicle{name}Upgrade', veh[key]['raycast']['upgrade'], False)
    assert abs(veh['inbound_within28m']['raycast']['upgrade'] - ray['scene']['upgrade']) < 0.05, 'text: inbound vehicles resemble the approach grid'
    assert veh['all']['raycast']['baseline'] < 0.6 * veh['inbound_within28m']['raycast']['baseline'], 'text: outbound vehicles lower the baseline'
    pose = sup['pose_exclusions']
    assert abs(pose['all']['raycast']['scene']['upgrade'] - ray['scene']['upgrade']) < 1e-12
    for key, name in (('sensor_outside_vehicle_footprints', 'Outside'), ('center_clearance_4m', 'Clearance')):
        frac(f'RcPose{name}Upgrade', pose[key]['raycast']['scene']['upgrade'], False)
    m['RcPoseMaxShift'] = f3(max(abs(pose[k]['raycast']['scene']['upgrade'] - ray['scene']['upgrade']) for k in pose))
    cross = sup['crossing_time_selection']
    m['RcCrossingPairs'] = str(cross['ordered_pairs'])
    for key, name in (('baseline_visible', 'Base'), ('upgrade_visible', 'Upgrade')):
        m[f'RcCrossing{name}Count'] = str(cross['raycast'][key]); frac(f'RcCrossing{name}', cross['raycast'][key] / cross['ordered_pairs'], False)
        m[f'RcPlanarCrossing{name}Count'] = str(cross['planar_same_code_path'][key])
    coh = sup['temporal_cohorts']
    assert abs(coh['eligible_2s']['raycast']['upgrade'] - ray['temporal_partner']['upgrade']) < 1e-12
    below = sorted(k for k, e in coh.items() if 1 - e['raycast']['upgrade'] <= infra_r['ego_partner'])
    assert below == ['post_anchor_continuity_2s'], 'text: only the post-landmark continuity cohort is below the instantaneous fraction'
    frac('RcCohortInfraContinuity', 1 - coh['post_anchor_continuity_2s']['raycast']['upgrade'], False)
    infra_c = [1 - e['raycast']['upgrade'] for e in coh.values()]
    m['RcCohortInfraMin'], m['RcCohortInfraMax'] = f3(min(infra_c)), f3(max(infra_c))
    assert all(e['raycast']['upgrade'] - e['raycast']['baseline'] > 0.5 for e in coh.values()), 'text: the onboard gain is large in every cohort'

    lines = ['% Generated by code/reproduction/build_tits_raycast_tables.py; do not edit numbers manually.']
    lines += [rf'\newcommand{{\{k}}}{{{val}}}' for k, val in m.items()]
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / 'tits_raycast_results.tex').write_text('\n'.join(lines) + '\n')

    # ---- Table III of the main manuscript --------------------------------------------------
    body = [r'\begin{tabular}{@{}lrrrrr@{}}', r'\toprule',
            r'Information objective & $O_B$ & $O_U$ & $\Delta O_{\rm onboard}$ & $\Delta O_{\rm infra}$ & 95\% interval for $\Delta O_{\rm infra}$ \\',
            r'\midrule']
    for k in ORDER:
        r = ray[k]
        body.append(' & '.join([ROW[k], *[f3(r[f]) for f in FIELDS], bracket(r['ci95_infrastructure_complementary'])]) + r' \\')
    body += [r'\bottomrule', r'\end{tabular}']
    (a.out_dir / 'tits_raycast_attribution_table.tex').write_text('\n'.join(body) + '\n')

    # ---- supplementary tables --------------------------------------------------------------
    t = {}
    t['RcTableAttribution'] = table(
        r'Observability attribution with the beam-level ray cast (main visibility model) on the full record, with $95$\% block-bootstrap '
        r'intervals ($120$~s blocks, $5{,}000$ replicates) for every quantity.', 'tab:s_rc_attrib',
        ['Information objective', '$O_B$', '$O_U$', r'$\Delta O_{\rm onboard}$', r'$\Delta O_{\rm infra}$'],
        [[ROW[k], *[f3(ray[k][f]) + r' {\footnotesize ' + bracket(ray[k]['ci95_' + f]) + '}' for f in FIELDS]] for k in ORDER],
        'lrrrr', '3pt', r'\footnotesize')
    t['RcTablePlanar'] = table(
        r'Infrastructure-complementary fraction $\Delta O_{\rm infra}$ under the ray cast and under planar shadows on the full record. '
        r'Each $O_U$ column belongs to the model named in the column to its right. The last column is the planar value divided by the ray-cast value.', 'tab:s_rc_planar',
        ['Information objective', r'$O_U$', r'$\Delta O_{\rm infra}$, ray cast', r'$O_U$', r'$\Delta O_{\rm infra}$, planar', 'Ratio'],
        [[ROW[k], f3(ray[k]['upgrade']), f3(infra_r[k]) + ' ' + bracket(ray[k]['ci95_infrastructure_complementary']), f3(planar[k]['upgrade']),
          f3(infra_p[k]) + ' ' + bracket(planar[k]['ci95_infrastructure_complementary']), f'{factor[k]:.2f}'] for k in ORDER],
        'lrrrrr', '5pt', r'\footnotesize')
    ap_r, ap_p = obj['scene_by_approach']['raycast'], obj['scene_by_approach']['planar']
    t['RcTableApproach'] = table(
        r'Scene-wide observability by approach on the full record ($15$ poses per approach), under the ray cast and under planar shadows.',
        'tab:s_rc_approach', ['Approach', 'Frame--pose units', '$O_B$, ray cast', '$O_U$, ray cast', '$O_B$, planar', '$O_U$, planar'],
        [[name.capitalize(), f"{ap_r[name]['n_configurations']:,}", f3(ap_r[name]['baseline']), f3(ap_r[name]['upgrade']),
          f3(ap_p[name]['baseline']), f3(ap_p[name]['upgrade'])] for name in ap_r], 'lrrrrr')
    t['RcTableSweep'] = table(
        r'Ray-cast settings changed one at a time on the $800$-frame, $60$-pose sample (point estimates; mean nonempty frame--pose fraction). '
        r'A road user is observable when at least $n_{\min}$ beams reach its box first. The first three value columns are scene-wide; ``zone'' is the conflict zone and ``both'' the third-party conflict with both participants required.', 'tab:s_rc_sweep',
        ['Setting', '$O_B$', '$O_U$', r'$\Delta O_{\rm infra}$', r'$\Delta O_{\rm infra}$, zone', r'$\Delta O_{\rm infra}$, both'],
        [[label, f3(v[name]['scene']['baseline']), f3(v[name]['scene']['upgrade']), f3(s_inf(name)), f3(s_inf(name, 'conflict_zone')),
          f3(s_inf(name, 'third_party_both'))] for name, label in SWEEP_ROWS], 'lrrrrr', '4pt', r'\footnotesize')
    t['RcTableThreshold'] = table(
        r'Beam threshold $n_{\min}$ for the vehicle-perspective objectives on their full cohorts: a conflict partner is observable when at least $n_{\min}$ '
        r'beams reach its box first. The first three value columns are the ego conflict-partner objective and the last three the $2$~s temporal objective.', 'tab:s_rc_threshold',
        [r'$n_{\min}$', '$O_B$', '$O_U$', r'$\Delta O_{\rm infra}$', '$O_B$ (2~s)', '$O_U$ (2~s)', r'$\Delta O_{\rm infra}$ (2~s)'],
        [[kk, f3(e['ego_partner']['baseline']), f3(e['ego_partner']['upgrade']), f3(1 - e['ego_partner']['upgrade']),
          f3(e['temporal_partner_2s']['baseline']), f3(e['temporal_partner_2s']['upgrade']), f3(1 - e['temporal_partner_2s']['upgrade'])]
         for kk, e in thr.items()], 'rrrrrrr')
    hz = det['temporal_horizons']
    t['RcTableTemporal'] = table(
        r'Temporal conflict-partner availability with the ray cast for $1$~s, $2$~s, and $3$~s look-back windows (each horizon on its full '
        r'eligible cohort; $95$\% block-bootstrap intervals). $U_B$ and $U_U$ are the mean unavailable times at $120^\circ$ and $360^\circ$.', 'tab:s_rc_temporal',
        ['Look-back', 'Perspectives', '$O_B$', '$O_U$', r'$\Delta O_{\rm infra}$', r'$U_B$ (s)', r'$U_U$ (s)'],
        [[f'{h}~s', f"{e['n_units']:,}", f3(e['estimate']['baseline']), f3(e['estimate']['upgrade']),
          f3(e['estimate']['infrastructure_complementary']) + ' ' + bracket(e['ci95']['infrastructure_complementary']),
          f"{e['mean_unavailable_s']['baseline']:.2f}", f"{e['mean_unavailable_s']['upgrade']:.2f}"] for h, e in sorted(hz.items())],
        'lrrrrrr', '5pt', r'\footnotesize')
    names = [('all_candidates', 'All candidates'), ('both_moving_at_least_0p3_mps', r'Both moving $\ge0.3$~m/s'),
             ('cpa_within_3s_and_1p5m', r'Projected close approach')]
    t['RcTableSubsets'] = table(
        r'Ego conflict-partner observability with the ray cast on stricter candidate subsets. Intervals are $95$\% block-bootstrap intervals; '
        r'the last column resamples unordered road-user pairs. A projected close approach is a projected separation of at most $1.5$~m at $0<t_{\rm CPA}\le3$~s.', 'tab:s_rc_subsets',
        ['Subset', 'Frames', 'Share', '$O_B$', '$O_U$', r'$\Delta O_{\rm infra}$', 'Pair clusters'],
        [[label, f"{sub[key]['n_units']:,}", f"{100 * sub[key]['share_of_perspective_frames']:.0f}\\%", f3(sub[key]['estimate']['baseline']),
          f3(sub[key]['estimate']['upgrade']),
          f3(sub[key]['estimate']['infrastructure_complementary']) + ' ' + bracket(sub[key]['ci95']['infrastructure_complementary']),
          bracket(sub[key]['pair_cluster_ci95']['infrastructure_complementary'])] for key, label in names], 'lrrrrrr', '4pt', r'\footnotesize')
    status_rows = []
    for key, label in names:
        for fov in (120, 360):
            s = sub[key]['status_fractions'][f'fov_{fov}']
            status_rows.append([label, f'${fov}^\\circ$', f3(s['visible']), f3(s['out_of_fov']), f3(s['out_of_range']), f3(s['not_reached'])])
    t['RcTableStatus'] = table(
        r'Status of the conflict partner with the ray cast. Field of view and range are tested on the partner center; ``not reached'' means '
        r'inside coverage with fewer than five beams on the box.', 'tab:s_rc_status',
        ['Subset', 'Coverage', 'Observable', 'Outside FOV', 'Outside range', 'Not reached'], status_rows, 'llrrrr', '5pt', r'\footnotesize')
    blocks = sorted({b for k in ORDER for b in ray[k]['ci95_infrastructure_complementary_by_block_s']}, key=int)
    t['RcTableBlocks'] = table(
        r'$95$\% intervals for $\Delta O_{\rm infra}$ with the ray cast at different bootstrap block lengths.', 'tab:s_rc_blocks',
        ['Information objective', *[f'{b}~s blocks' for b in blocks]],
        [[ROW[k], *[bracket(ray[k]['ci95_infrastructure_complementary_by_block_s'][b]) for b in blocks]] for k in ORDER],
        'l' + 'r' * len(blocks), '5pt', r'\footnotesize')
    w = det['window_variation']
    t['RcTableWindows'] = table(
        rf"Vehicle-perspective objectives with the ray cast across the ${w['complete_windows']}$ complete $200$~s windows of the record.",
        'tab:s_rc_windows', ['Quantity', 'Minimum', 'Median', 'Maximum'],
        [[label, *[f3(spread[key][s]) for s in ('min', 'median', 'max')]] for key, label in
         (('ego_partner_baseline', 'Ego conflict partner, $O_B$'), ('ego_partner_infrastructure_complementary', r'Ego conflict partner, $\Delta O_{\rm infra}$'),
          ('temporal_partner_baseline', 'Temporal conflict partner (2~s), $O_B$'),
          ('temporal_partner_infrastructure_complementary', r'Temporal conflict partner (2~s), $\Delta O_{\rm infra}$'))], 'lrrr')
    t['RcTableClass'] = table(
        r'Observability by road-user class on the $800$-frame, $60$-pose sample (pooled object--frame--pose fractions within each class), '
        r'with the ray cast and under planar shadows.', 'tab:s_rc_class',
        ['Class', 'Observations', '$O_B$, ray cast', '$O_U$, ray cast', '$O_B$, planar', '$O_U$, planar'],
        [[c.capitalize(), f"{e['observations']:,}", f3(e['baseline']), f3(e['upgrade']), f3(e['planar']['baseline']), f3(e['planar']['upgrade'])]
         for c, e in cls.items()], 'lrrrrr')
    t['RcTableFov'] = table(
        r'Horizontal field of view with the ray cast on the $800$-frame, $60$-pose sample ($35$~m range; mean nonempty frame--pose fraction). '
        r'The last column gives the scene-wide value under planar shadows.', 'tab:s_rc_fov',
        ['Field of view', 'Scene-wide', 'Nearby', 'Conflict zone', 'Scene-wide, planar'],
        [[f'${f}^\\circ$', f3(e['scene']), f3(e['nearby']), f3(e['conflict_zone']), f3(e['planar_scene'])] for f, e in fov_sweep.items()], 'lrrrr')
    t['RcTableScore'] = table(
        r'Detector-score threshold $\tau$ with the ray cast on the $800$-frame sample (pooled observations). The reference and the blockers are '
        r'fixed; a road user counts as observed onboard, or as accepted from the roadside, only if its roadside detection score is at least $\tau$.',
        'tab:s_rc_score', [r'$\tau$', r'$120^\circ$, ray cast', r'$360^\circ$, ray cast', r'$120^\circ$, planar', r'$360^\circ$, planar', 'Infrastructure accepted'],
        [[tau, f3(e['baseline']), f3(e['upgrade']), f3(e['planar']['baseline']), f3(e['planar']['upgrade']), f3(e['infrastructure_accepted'])]
         for tau, e in sc.items()], 'lrrrrr', '4pt', r'\footnotesize')
    pose_names = (('all', 'All grid poses'), ('sensor_outside_vehicle_footprints', 'Sensor outside vehicle footprints'), ('center_clearance_4m', 'Ego-center clearance $4$~m'))
    t['RcTablePoses'] = table(
        r'Full-record scene-wide observability under grid-pose exclusions, with the ray cast and under planar shadows.', 'tab:s_rc_poses',
        ['Grid subset', 'Frame--pose units', '$O_B$, ray cast', '$O_U$, ray cast', '$O_B$, planar', '$O_U$, planar'],
        [[label, f"{pose[k]['raycast']['n_configurations']:,}", f3(pose[k]['raycast']['scene']['baseline']), f3(pose[k]['raycast']['scene']['upgrade']),
          f3(pose[k]['planar_same_code_path']['scene']['baseline']), f3(pose[k]['planar_same_code_path']['scene']['upgrade'])] for k, label in pose_names], 'lrrrrr', '4pt', r'\footnotesize')
    veh_names = (('all', 'All recorded vehicles'), ('within28m', 'Within $28$~m of the center'), ('inbound_within28m', 'Inbound, within $28$~m'))
    t['RcTableVehicles'] = table(
        r'Full-record scene-wide observability from recorded vehicle viewpoints (each car or truck in each frame as the ego vehicle, '
        r'removed from its own scene), with the ray cast and under planar shadows.', 'tab:s_rc_vehicles',
        ['Subset', 'Ego observations', '$O_B$, ray cast', '$O_U$, ray cast', '$O_B$, planar', '$O_U$, planar'],
        [[label, f"{veh[k]['n_ego_observations']:,}", f3(veh[k]['raycast']['baseline']), f3(veh[k]['raycast']['upgrade']),
          f3(veh[k]['planar_same_code_path']['baseline']), f3(veh[k]['planar_same_code_path']['upgrade'])] for k, label in veh_names], 'lrrrrr', '4pt', r'\footnotesize')
    coh_names = {'eligible_1s': 'Eligible 1 s', 'eligible_2s': 'Eligible 2 s', 'eligible_3s': 'Eligible 3 s', 'common_3s_1s': 'Common cohort, 1 s',
                 'common_3s_2s': 'Common cohort, 2 s', 'common_3s_3s': 'Common cohort, 3 s', 'strict_cpa_supported_2s': 'Strict CPA-supported, 2 s',
                 'anchor_flagged_2s': 'Anchor-flagged, 2 s', 'post_anchor_continuity_2s': 'Post-anchor continuity, 2 s'}
    assert set(coh) == set(coh_names)
    t['RcTableCohorts'] = table(
        r'Temporal conflict-partner availability across window definitions, with the ray cast and under planar shadows (equal-perspective means).',
        'tab:s_rc_cohorts', ['Cohort', 'Perspectives', 'Pairs', '$O_B$', '$O_U$', r'$\Delta O_{\rm infra}$', '$O_B$, planar', '$O_U$, planar'],
        [[coh_names[k], f"{e['n_ordered_perspectives']:,}", f"{e['n_unordered_pairs']:,}", f3(e['raycast']['baseline']), f3(e['raycast']['upgrade']),
          f3(1 - e['raycast']['upgrade']), f3(e['planar']['baseline']), f3(e['planar']['upgrade'])] for k, e in ((k, coh[k]) for k in coh_names)],
        'lrrrrrrr', '4pt', r'\footnotesize')
    out = ['% Generated by code/reproduction/build_tits_raycast_tables.py; do not edit numbers manually.']
    out += [rf'\newcommand{{\{name}}}{{%' + '\n' + text + '\n}' for name, text in t.items()]
    (a.out_dir / 'tits_raycast_tables.tex').write_text('\n'.join(out) + '\n')
    (a.out_dir / 'tits_raycast_provenance.json').write_text(json.dumps({
        'script_sha256': sha(__file__), 'inputs_sha256': {a.objectives.name: sha(a.objectives), a.sweep.name: sha(a.sweep), a.supplement.name: sha(a.supplement)},
        'analysis_provenance': obj['provenance'], 'supplement_provenance': sup['provenance'], 'settings': obj['settings'],
        'checks': obj['checks'], 'supplement_checks': sup['checks'],
        'ordering_by_infrastructure_complementary_fraction': {'raycast': rank(infra_r), 'planar': rank(infra_p)},
        'planar_over_raycast': factor, 'macros': m}, indent=2) + '\n')
    print(json.dumps(m, indent=1))


if __name__ == '__main__':
    main()
