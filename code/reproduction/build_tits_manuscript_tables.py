#!/usr/bin/env python3
"""Generate manuscript numbers directly from the matched T-ITS aggregate release."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def table(headers, rows, spec=None):
    spec = spec or ('l' + 'r' * (len(headers) - 1))
    return '\n'.join([r'\begin{tabular}{@{}' + spec + r'@{}}', r'\toprule',
                     ' & '.join(headers) + r' \\', r'\midrule',
                     *[' & '.join(map(str, row)) + r' \\' for row in rows],
                     r'\bottomrule', r'\end{tabular}', ''])


PLANAR_LABELS = {'Block-bootstrap 95': 'tab:s_pl_intervals', 'Sensitivity of the 95': 'tab:s_pl_blocks', 'Vehicle-perspective objectives in consecutive': 'tab:s_pl_windows',
                 'Ego conflict-partner observability on stricter': 'tab:s_pl_subsets', 'Temporal conflict-partner availability across': 'tab:s_pl_temporal'}


def block(caption, headers, rows, spec=None, colsep=None):
    # These tables come from the planar-shadow analysis; the main model of the manuscript is the beam-level ray cast.
    if 'Vertical-clearance' not in caption:
        caption += ' Visibility is decided by planar shadows.'
    label = next((r'\label{' + v + '}' for k, v in PLANAR_LABELS.items() if caption.startswith(k)), '')
    return '\n'.join([r'\begin{table}[htbp]', r'\centering\small' + (r'\setlength{\tabcolsep}{' + colsep + '}' if colsep else ''),
                     table(headers, rows, spec), r'\caption{' + caption + '}' + label,
                     r'\end{table}', ''])


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--analysis-dir', required=True, type=Path)
    p.add_argument('--out-dir', required=True, type=Path)
    a = p.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    inputs = {}

    def read(name):
        path = a.analysis_dir / name
        inputs[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        return json.loads(path.read_text())

    d = read('information_attribution.json')
    assert d['provenance']['frame_count'] == 40793 and not d['provenance']['sample_only']
    tasks = {r['task_id']: r for r in d['tasks']}
    for row in tasks.values():
        b, u, c = [row[k] for k in ('baseline', 'upgrade', 'cooperative')]
        assert 0 <= b <= u <= c <= 1 and row['lost'] == 0
        assert abs(row['onboard_recoverable'] - (u-b)) < 1e-10
        assert abs(row['infrastructure_complementary'] - (c-u)) < 1e-10
    macros = {}
    for prefix, key in [('Scene','scene'),('Partner','ego_partner'),('Temporal','temporal_partner')]:
        row = tasks[key]
        for suffix, field in [('Base','baseline'),('Upgrade','upgrade'),('Gain','onboard_recoverable'),('Infra','infrastructure_complementary')]:
            macros[prefix+suffix] = f'{row[field]:.3f}'
            macros[prefix+suffix+'Pct'] = f'{100*row[field]:.1f}'
    t = tasks['temporal_partner']
    assert t['n_units'] == 20 * t['n_ordered_perspectives']
    macros['TemporalUnavailableBase'] = f"{t['baseline_unavailable_s']:.2f}"
    macros['TemporalUnavailableUpgrade'] = f"{t['upgrade_unavailable_s']:.2f}"
    v = read('vertical_rerun.json')
    macros['VerticalPlanar'] = f"{v['results']['360']['rows'][0][2]:.3f}"
    macros['VerticalCorrected'] = f"{v['results']['360']['rows'][0][3]:.3f}"
    # Sampling uncertainty, candidate population and window variation (bootstrap_tits_uncertainty.py).
    unc = read('uncertainty.json')
    ref = str(unc['method']['reference_block_s'])
    fields = [('Base','baseline'),('Upgrade','upgrade'),('Gain','onboard_recoverable'),('Infra','infrastructure_complementary')]
    for key, entry in unc['tasks'].items():
        assert entry['reference_block_s'] == int(ref), 'reference block unavailable for ' + key
        for _, field in fields:
            assert abs(entry['estimate'][field] - tasks[key][field]) < 1e-9
            lo_, hi_ = entry['block_ci95'][ref][field]
            assert lo_ <= tasks[key][field] <= hi_
    ci = lambda key, field: '{:.3f}--{:.3f}'.format(*unc['tasks'][key]['block_ci95'][ref][field])
    for prefix, key in [('Scene','scene'),('Partner','ego_partner'),('Temporal','temporal_partner')]:
        for suffix, field in fields:
            macros[prefix+suffix+'CI'] = ci(key, field)
    for prefix, key in [('ThirdBoth','third_party_both'),('ThirdAny','third_party_any'),('Nearby','nearby'),('Zone','conflict_zone')]:
        macros[prefix+'Infra'] = f"{tasks[key]['infrastructure_complementary']:.3f}"
        macros[prefix+'InfraPct'] = f"{100*tasks[key]['infrastructure_complementary']:.1f}"
    macros['SceneInfraFirst'] = f"{1-tasks['scene']['baseline']:.3f}"
    macros['PartnerInfraFirst'] = f"{1-tasks['ego_partner']['baseline']:.3f}"
    pop = unc['candidate_population']
    count = lambda n: f'{n:,}'.replace(',', '{,}')
    for name, value in [('CandPairFrames',pop['pair_frames']),('CandPairs',pop['unordered_pairs']),
                        ('CandVehPairFrames',pop['vehicle_involved_pair_frames']),('CandVehPairs',pop['vehicle_involved_pairs']),
                        ('CandVehVehPairFrames',pop['vehicle_vehicle_pair_frames']),('CandTcpaPairFrames',pop['finite_tcpa_pair_frames']),
                        ('CandProximityPairFrames',pop['proximity_only_pair_frames']),('PartnerFrames',pop['ordered_ego_partner_frames']),
                        ('ThirdPartyUnits',tasks['third_party_both']['n_units']),
                        ('TemporalCandidates',tasks['ego_partner']['n_ordered_perspectives']),
                        ('TemporalPerspectives',t['n_ordered_perspectives']),('TemporalPairs',t['n_unordered_pairs']),
                        ('TemporalSamples',t['n_units'])]:
        macros[name] = count(value)
    assert tasks['ego_partner']['n_units'] == pop['ordered_ego_partner_frames']
    assert tasks['ego_partner']['n_unordered_pairs'] == pop['vehicle_involved_pairs']
    subsets = unc['ego_partner_candidate_subsets']
    allc = subsets['all_candidates']['status_fractions']
    macros['PartnerBaseOutFov'] = f"{allc['fov_120'].get('out_of_fov',0):.3f}"
    macros['PartnerBaseOccluded'] = f"{allc['fov_120'].get('occluded',0):.3f}"
    macros['PartnerUpgradeOccluded'] = f"{allc['fov_360'].get('occluded',0):.3f}"
    macros['PartnerUpgradeOutRange'] = f"{allc['fov_360'].get('out_of_range',0):.3f}"
    macros['PartnerMedianRange'] = f"{subsets['all_candidates']['median_partner_range_m']:.2f}"
    macros['PartnerInfraMoving'] = f"{subsets['both_moving_at_least_0p3_mps']['estimate']['infrastructure_complementary']:.3f}"
    macros['PartnerInfraCpa'] = f"{subsets['cpa_within_3s_and_1p5m']['estimate']['infrastructure_complementary']:.3f}"
    macros['PartnerMovingShare'] = f"{100*subsets['both_moving_at_least_0p3_mps']['share_of_perspective_frames']:.0f}"
    cohorts = read('temporal/behavioral_observability_summary.json')['cohorts']
    macros['TemporalCommonPerspectives'] = count(cohorts['common_3s_2s']['all:all']['n_ordered_perspectives'])
    var = unc['window_variation']
    macros['WindowCount'] = str(var['complete_windows'])
    for prefix, key in [('PartnerInfraWin','ego_partner_infrastructure_complementary'),('PartnerBaseWin','ego_partner_baseline'),
                        ('TemporalInfraWin','temporal_partner_infrastructure_complementary')]:
        for suffix in ('min','median','max'):
            macros[prefix+suffix.capitalize()] = f"{var['range'][key][suffix]:.3f}"
    (a.out_dir/'tits_results.tex').write_text('% Generated from verified aggregates; do not edit numbers manually.\n' +
        '\n'.join('\\newcommand{\\'+k+'}{'+val+'}' for k,val in macros.items())+'\n')

    labels = {'scene':'Scene-wide','nearby':'Nearby','conflict_zone':'Conflict zone',
              'third_party_any':'Third-party conflict: at least one',
              'third_party_both':'Third-party conflict: both',
              'ego_partner':'Ego conflict partner','temporal_partner':'Temporal conflict partner (2 s)'}
    bracket = lambda key, field: '[{:.3f}, {:.3f}]'.format(*unc['tasks'][key]['block_ci95'][ref][field])
    rows = [[labels[k], *[f'{r[f]:.3f}' for f in ('baseline','upgrade','onboard_recoverable','infrastructure_complementary')],
             bracket(k, 'infrastructure_complementary')] for k,r in tasks.items()]
    (a.out_dir/'tits_attribution_table.tex').write_text(table(
        ['Information objective','$O_B$','$O_U$',r'$\Delta O_{\rm onboard}$',r'$\Delta O_{\rm infra}$',r'95\% interval for $\Delta O_{\rm infra}$'], rows))
    # Supplementary uncertainty, window-variation and candidate-subset tables.
    rows = [[labels[k], *[bracket(k, f) for f in ('baseline','upgrade','onboard_recoverable','infrastructure_complementary')]] for k in tasks]
    replicates = f"{unc['method']['replicates']:,}".replace(',', '{,}')
    utext = block(r'Block-bootstrap 95\% intervals for the attribution values (circular moving-block bootstrap over frames, ' + ref + r'~s blocks, ' + replicates + ' replicates).',
        ['Information objective','$O_B$','$O_U$',r'$\Delta O_{\rm onboard}$',r'$\Delta O_{\rm infra}$'], rows)
    lengths = [b for b in map(str, unc['method']['block_lengths_s']) if all(b in e['block_ci95'] for e in unc['tasks'].values())]
    rows = []
    for k in tasks:
        e = unc['tasks'][k]
        row = [labels[k], *['[{:.3f}, {:.3f}]'.format(*e['block_ci95'][b]['infrastructure_complementary']) for b in lengths]]
        row.append('[{:.3f}, {:.3f}]'.format(*e['pair_cluster_ci95']['infrastructure_complementary']) if 'pair_cluster_ci95' in e else '--')
        rows.append(row)
    utext += block(r'Sensitivity of the 95\% interval for $\Delta O_{\rm infra}$ to the bootstrap block length, with a pair-cluster bootstrap for the vehicle-perspective objectives.',
        ['Information objective', *[b + '~s blocks' for b in lengths], 'Pair clusters'], rows, colsep='4pt')
    rows = []
    for w in var['windows']:
        f3 = lambda v: '--' if v is None else f'{v:.3f}'
        rows.append([f"{w['frames'][0]}--{w['frames'][1]}", f"{w['ego_partner_n']:,}".replace(',', '{,}'), f3(w['ego_partner_baseline']), f3(w['ego_partner_upgrade']),
                     w['temporal_partner_n'], f3(w['temporal_partner_baseline']), f3(w['temporal_partner_upgrade'])])
    utext += block(r'Vehicle-perspective objectives in consecutive 200~s windows of the record. Temporal perspectives are assigned to the window containing their landmark $t_e$.',
        ['Frames','Partner frames','$O_B$','$O_U$','Temporal perspectives','$O_B$','$O_U$'], rows)
    names = {'all_candidates':'All screened candidates','both_moving_at_least_0p3_mps':r'Both road users moving ($\ge 0.3$~m/s)',
             'cpa_within_3s_and_1p5m':r'Projected separation $\le 1.5$~m at $0<t_{\rm CPA}\le 3$~s'}
    rows = []
    for key, label in names.items():
        e = subsets[key]; est = e['estimate']
        rows.append([label, f"{e['n_units']:,}".replace(',', '{,}'), f"{est['baseline']:.3f}", f"{est['upgrade']:.3f}", f"{est['infrastructure_complementary']:.3f}",
                     '[{:.3f}, {:.3f}]'.format(*e['block_ci95'][ref]['infrastructure_complementary'])])
    utext += block(r'Ego conflict-partner observability on stricter subsets of the screened candidate pair-frames.',
        ['Candidate subset','Partner frames','$O_B$','$O_U$',r'$\Delta O_{\rm infra}$',r'95\% interval'], rows)
    (a.out_dir/'tits_uncertainty_tables.tex').write_text(utext)
    res = read('angular_resolution_sensitivity.json')['results']
    sens = block('Angular-resolution sensitivity on the shared 800-frame, 60-pose sample; values show mean scene-wide observability for the baseline onboard ($120^\\circ$) and changed onboard ($360^\\circ$) configurations.',
        ['Full-circle bins',r'Width ($^\circ$)',r'$O_B$ ($120^\circ$)',r'$O_U$ ($360^\circ$)'],
        [[n,f'{360/n:.4f}',*[f"{next(r['scene'] for r in res if r['theta_bins_full_circle']==n and r['fov_deg']==f):.4f}" for f in (120,360)]] for n in (360,1080,2160)])
    grid = read('grid_attribution_sensitivity.json')['results']
    names={'all':'All grid poses','sensor_outside_all_vehicle_footprints':'Sensor outside vehicle footprints','center_clearance_4m':'Ego-center clearance 4 m'}
    rows=[]
    for row in grid:
        if row['subset'] not in names: continue
        r = next(x for x in row['tasks'] if x['task_id']=='scene')
        rows.append([names[row['subset']],f"{row['n_configurations']:,}",f"{r['baseline']:.4f}",f"{r['upgrade']:.4f}"])
    assert len(rows)==3
    sens += block('Full-record scene-wide observability under grid-pose exclusions, evaluated with identical inclusion masks across onboard configurations.',
                  ['Grid subset','Configurations','$O_B$','$O_U$'],rows)
    veh=read('vehicle_as_ego.json')
    names={'all':'All measured vehicle egos','within28m':'Within 28 m','inbound_within28m':'Inbound, within 28 m'}
    rows=[]
    for key,label in names.items():
        b,u=veh['120_yaw'][key],veh['360_yaw'][key]
        assert b['n_ego_observations']==u['n_ego_observations']
        rows.append([label,f"{b['n_ego_observations']:,}",f"{b['intersection_wide_visibility']:.4f}",f"{u['intersection_wide_visibility']:.4f}"])
    sens += block('Full-record scene-wide observability from recorded vehicle viewpoints; baseline onboard ($O_B$, $120^\\circ$) and changed onboard ($O_U$, $360^\\circ$) configurations share each subset.',
                  ['Subset','Ego observations','$O_B$','$O_U$'],rows)
    sens += block('Vertical-clearance sensitivity at 1.8 m onboard sensor height on the shared 800-frame sample (pooled object observations).',
        ['Field of view','Planar','Vertical test','Infrastructure-complementary'],
        [[f"${f}^\\circ$",f"{v['results'][f]['rows'][0][2]:.4f}",f"{v['results'][f]['rows'][0][3]:.4f}",f"{1-v['results'][f]['rows'][0][3]:.4f}"] for f in ('120','360')])
    conf=read('confidence_rerun.json');rows=[]
    for tau in (.3,.5,.7,.9):
        i=conf['thresholds'].index(tau)
        rows.append([f'{tau:.2f}',*[f"{conf['series'][k][i]:.4f}" for k in ('forward120','surround360','v2i')]])
    sens += block('Confidence-threshold sensitivity relative to the fixed roadside reference, retaining all geometric blockers.',
                  [r'Threshold $\tau$',r'Baseline ($120^\circ$)',r'Changed ($360^\circ$)','Infrastructure accepted'],rows)
    (a.out_dir/'tits_sensitivity_tables.tex').write_text(sens)
    path=a.analysis_dir/'temporal/aggregate_summary.csv'
    inputs['temporal/aggregate_summary.csv']=hashlib.sha256(path.read_bytes()).hexdigest()
    rows=list(csv.DictReader(path.open()))
    names={'eligible_1s':'Eligible 1 s','eligible_2s':'Eligible 2 s','eligible_3s':'Eligible 3 s',
           'common_3s_1s':'Common cohort, 1 s','common_3s_2s':'Common cohort, 2 s','common_3s_3s':'Common cohort, 3 s',
           'strict_cpa_supported_2s':'Strict CPA-supported, 2 s','anchor_flagged_2s':'Anchor-flagged, 2 s',
           'post_anchor_continuity_2s':'Post-anchor continuity, 2 s','one_second_speed_bins_2s':'1 s speed chords, 2 s'}
    out=[]
    for key in dict.fromkeys(r['cohort'] for r in rows):
        allrows=[r for r in rows if r['cohort']==key and r['group_by']=='all' and r['group']=='all']
        if len(allrows)!=2:continue
        pair={int(r['fov_deg']):r for r in allrows};b,u=pair[120],pair[360]
        label=names.get(key,key.replace('_',' '))
        out.append([label,b['n_ordered_perspectives'],b['n_unordered_pairs'],f"{float(b['mean_visible_fraction']):.4f}",f"{float(u['mean_visible_fraction']):.4f}"])
    (a.out_dir/'tits_temporal_tables.tex').write_text(block('Temporal conflict-partner availability across window definitions. Baseline onboard ($120^\\circ$) and changed onboard ($360^\\circ$) configurations share each cohort; values show equal-perspective means.',
        ['Cohort','Perspectives','Pairs',r'$O_B$ ($120^\circ$)',r'$O_U$ ($360^\circ$)'],out))
    variation=read('spatial_class_variation.json')
    assert variation['design']['configurations']==48000 and all(variation['checks'].values())
    classes=variation['road_user_classes']
    assert sum(r['counts']['total'] for r in classes)==566880
    text=block('Observability by road-user class on the shared 800-frame sample (pooled object--frame--pose fractions within each class).',
        ['Class','Observations','$O_B$','$O_U$'],
        [[r['road_user_class'].capitalize(),f"{r['counts']['total']:,}",f"{r['baseline']:.4f}",f"{r['upgrade']:.4f}"] for r in classes])
    rows=[]
    for approach in variation['by_approach']:
        row=next(r for r in approach['scopes'] if r['scope']=='scene')
        poses=[next(s for s in r['scopes'] if s['scope']=='scene') for r in variation['by_fixed_pose'] if r['approach']==approach['approach']]
        assert len(poses)==15
        rows.append([approach['approach'].capitalize(),f"{row['baseline']:.4f}",f"{row['upgrade']:.4f}",
                     *[f"{min(r[k] for r in poses):.3f}--{max(r[k] for r in poses):.3f}" for k in ('baseline','upgrade')]])
    text+=block('Spatial variation in scene-wide observability on the shared 800-frame sample. Approach means average 15 fixed poses; pose ranges report the minimum and maximum time-averaged pose values on each approach.',
        ['Approach','Mean $O_B$','Mean $O_U$','Pose range $O_B$','Pose range $O_U$'],rows)
    text+=block('Nearest-blocker occlusion summary on the shared 800-frame sample. Each blocker occurrence represents a frame--pose instance in which that vehicle hides at least one in-coverage target.',
        ['FoV','Blocker class','Hidden targets','Blocker occurrences','Targets per blocker'],
        [[f"${r['fov_deg']}^\\circ$",r['blocker_class'].capitalize(),f"{r['occluded_target_count']:,}",f"{r['blocker_pose_occurrences_with_shadow']:,}",
          f"{r['mean_targets_per_shadow_casting_blocker_pose']:.3f}"] for r in variation['occluder_classes']])
    (a.out_dir/'tits_variation_tables.tex').write_text(text)
    (a.out_dir/'tits_table_provenance.json').write_text(json.dumps({'input_sha256':inputs,'macro_values':macros,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2)+'\n')


if __name__=='__main__':
    main()
