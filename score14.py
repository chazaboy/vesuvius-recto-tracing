"""Audit the public aggregate ledger using Python's standard library. No CT or network required."""
import hashlib,json,sys,argparse,math
from pathlib import Path
def check(test,reason):
    if not test:raise ValueError(reason)
def digest(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def inventory(root):
    files={}
    for line in (root/'SHA256SUMS.txt').read_text('utf8').splitlines():
        if not line:continue
        key,name=line.split('  ',1)
        p=(root/name).resolve()
        check(p.is_relative_to(root)and p.is_file()and name not in files,'Incorrect entry '+name)
        check(digest(p)==key,'Digest mismatch for '+name)
        files[name]=key
    check('study.json'in files and 'rc14.py'in files,'Incomplete manifest')
    return len(files)
def total(rows,key):return sum(x[key]for x in rows)
def audit_links(z,out):
    f=z['link'];out['two_click']={}
    for span in ('64','128'):
        p=f['replay'][span];s=f['secondary'][span]
        for k in ('combined','selected'):
            for grp,bins in [('all',range(5)),('new',range(3)),('overlap',range(3,5))]:
                r=p[grp][k];rows=[p[str(j)][k]for j in bins]
                for key in ('n','over4','worst4','worst8','good','alternatives','correct','both'):
                    check(r[key]==total(rows,key),'Published two-click denominator '+key)
                check(math.isclose(r['mean']*r['n'],sum(row['mean']*row['n']for row in rows),abs_tol=1.e-5),'Path mean')
                check(r['n']==r['good']+r['worst4'] and r['both']<=r['correct']<=r['alternatives']<=r['n'],'Path bounds')
            for key in ('n','ok','far','parallel','chosen','joint'):
                check(s['groups']['all'][k][key]==total([row[k]for row in s['cubes']],key),'Secondary denominator')
        a,b=[p['all'][k]for k in ('combined','selected')]
        check(a['n']==b['n']and a['alternatives']==b['alternatives'],'Pair count')
        out['two_click'][span]=dict(n=a['n'],previous=a['good'],rc14=b['good'],peer_other_choice=a['correct'],rc14_other_choice=b['correct'],choices=b['alternatives'])
    e=f['interaction']['edit']['all']
    for k,d in [('over4',''),('worst4','peak_')]:
        check(e['before'][k]==f['replay']['128']['all']['selected'][k],'Simulated input')
        check(e['before'][k]-e['after'][k]==e[d+'fixed']-e['introduced'if not d else'peak_new'],'Simulated edit')
    check(e['clicked']>=e['improved']+e['worse'],'Click budget')
    qa=f['wire'];native=qa['native']
    check(qa['step4_exact']and qa['level2_origin_nonzero']and qa['clicks_preserved']==8 and native['negative_exit']!=0,'Coordinate check')
    check(all(t['valid']==t['points']==65 and t['max_error']==0 for t in native['assets']),'Fixture check')
    out['omitted_control']={}
    for k,r in f['controls'].items():
        c=r['total'];m=c['selected'];a=c['combined'];v=c['pair']
        u=f['expanded'][k]
        check(a['n']==m['n']==r['full_support']['selected']['n']+u['retested']and r['border_used']==u['retested'],'Halo count')
        check(a['over4']-m['over4']==v['fixed']-v['new_errors'],'Omission errors')
        check(abs(u['after']['selected']['over4']-m['over4'])<=u['changed'],'Boundary discrepancy')
        out['omitted_control'][k]=dict(n=m['n'],explicit=r['verified'],peer_gt4=a['over4'],rc14_gt4=m['over4'],edge_retests=u['retested'],edge_changes=u['changed'])
def audit_dispatch(z,out):
    d=z['dispatch']
    out['duration_limited']={}
    for g in ('A','B'):
        h=out['duration_limited'][g]={}
        for k,a in d[g]['overall'].items():
            v=[s['values'][k]for s in d[g]['rolls'].values()]
            check(a['n5']==total(v,'n5'),'Deadline coverage')
            for lim in ('at5','all'):
                for key in ('tp','fp','dense'):
                    check(math.isclose(a[lim][key],sum(t[lim][key]for t in v),abs_tol=1.e-6),'Budget sum '+k)
            h[k]=[a['n5'],a['at5']['tp'],a['at5']['fp']]
        check(d[g]['overall']['long']['all']==d[g]['overall']['fixed4']['all'],'Long policy count')
    o=d['ordered']['scores']
    check(o['long']['equal']==o['fixed4']['equal'],'Ordered full convergence')
    for k,t in o.items():
        check(sum(r['measured']for r in t['time'].values())==825,'Ordered study size')
    out['duration_limited']['ordered_15s']={k:t['prefix15']['tiles']for k,t in o.items()if k!='long'}
def audit_turn(z,out):
    f=z['oxford'];p=f['data']['primary'];q=p['all']
    steps=[r for k,r in p.items()if k.startswith('station')]
    check(len(steps)==15,'Station count')
    out['new_material']={}
    for k,v in f['times'].items():
        check(v['n']==45 and q[k]['late']==10*(45-v['under60']),'Time limit')
        for tag,r in p.items():
            t=r[k]
            check(t['total']==sum(t[a]for a in ('right','wrong','both','none','missing')),'Winding outcomes')
            check(t['right']+t['wrong']+t['both']==t['near_target']+t['near_other']+t['tied'],'Nearest mark')
        for r in ([u[k]for u in steps],[p['middle'][k],p['outside'][k]],[p['close'][k],p['over8'][k]]):
            check(all(total(r,col)==n for col,n in q[k].items()),'Station sums')
        out['new_material'][k]={a:q[k][a]for a in ['total','right','wrong','both','none','missing']}
        if k!='RC14':
            for event,s in q['change_'+k].items():
                if event!='transitions':
                    check(q['RC14'][event]-q[k][event]==s['delta']==s['gained']-s['lost'],'Paired changes')
def audit_replication(z,out):
    study=z['replication']
    u=study['primary'];a=u['all']
    sites=[r for k,r in u.items()if k.startswith('station')]
    check(len(sites)==14,'Replication site count')
    out['turn_replication']={}
    for name,cost in study['times'].items():
        v=a[name]
        check(cost['under60']==cost['n']==42 and v['total']==420,'Replication coverage')
        check(sum(v[k]for k in ('right','wrong','both','none','missing'))==420,'Turn identity accounting')
        check(all(total([r[name]for r in sites],k)==t for k,t in v.items()),'Replication sums')
        if name!='texture':
            for f in ('right','wrong','near_target','near_other'):
                r=a['change_'+name][f]
                check(r['gained']-r['lost']==r['delta']==a['texture'][f]-v[f],'Paired change by turn')
        out['turn_replication'][name]=[v[t]for t in ('right','wrong','both','none')]
    for name,table in study['common'].items():
        m=table['node']['matrix'];q=table['node']['decisive']
        check(sum(sum(r)for r in m)==420 and len(m)==4,'Turn matrix')
        check(q['first']==sum(m[1][1:3])and q['second']==m[1][1]+m[2][1],'Matched decisions')
        check(q['n']==sum(sum(r[1:3])for r in m[1:3]),'Decisive opportunities')
def audit_photos(z,out):
    out['ir']={}
    for obj,d in z['ir'].items():
        s=d['metrics']
        for k in ('orient','solo','flip'):
            p=d['verified'][k]
            check(p['changed']==0 and p['windows']==d['measurements']and p['checked']==d['physical'],'Order validation')
        check(d['verified']['flip_order_match'],'Reversed exposure')
        a,b=[s[k]['full']for k in ('four','orient')]
        check(a['limit']==a['fp']==b['limit']==b['fp'],'Infrared FPs')
        check(b['tp']-a['tp']==d['paired']['orient_four']['tp']['delta'],'Infrared recall difference')
        check(s['four-up']['full']==b,'Order-only contribution')
        check(b['background']+b['positive']==d['judged'],'Judged IR pixels')
        out['ir'][obj]=dict(before=a['tp'],after=b['tp'],fp=a['fp'],worst=[a['worst'],b['worst']])
    u=z['inkr'];n=0;delta=0
    for d in u['rolls'].values():
        h=d['reference']['atleast']
        check(h['n']==h['inside']and h['fp']==h['fn']==0 and h['equal']==1,'Proxy label attribution')
        n+=h['n']
        for entry in d['recipes'].values():
            check(entry['identical']and len(entry['trials'])==3,'Repeat score stability')
        b,c=[d['recipes'][k]['scores']['warm5']for k in ('fixed4','calibrated')]
        check(b['fp']==c['fp'],'Equal FP budget on strip proxy')
        delta+=c['tp']-b['tp']
    check(delta==u['warm']['calibrated']['tp']['delta'],'Paired proxy change')
    out['derived_labels']=dict(reconstructed=n,proxy_delta=delta)
    check(sum(d['gap']['RC14']['n']for d in u['rolls'].values())==18,'Strip gaps')
def audit_native(z,out):
    d=z['tensor'];tot=d['all']
    out['native_gaps']={}
    for m,t in tot.items():
        for k in t:
            check(math.isclose(total([r[m]for r in d['time60'].values()],k),t[k],abs_tol=1.e-5),'Roll sum '+k)
        check(t['strict']<=t['full']<=t['completed']<=t['n']==21,'Native gap counts')
        check(t['right']+t['far']<=t['visited']<=1521*21,'Native grid')
        check(t['strict']>=d['prefix'][m]['strict'],'Time prefix')
        check(d['no1451'][m]['right']+d['time60']['PHerc1451'][m]['right']==t['right'],'Matched sets')
        if m in ('RC11','RC12','RC13','RC14','Infill','Mend','PPT','RC14-20'):
            out['native_gaps'][m]=dict(complete=t['strict'],nodes=t['right'],far=t['far'],within5=d['prefix'][m]['strict'])
    for m,v in d['delta'].items():
        paired=d['no1451'] if m in ('RC11','RC12','RC13') else tot
        check(v['sites']==paired['RC14']['n'],'Paired gap population')
        for k in ('strict','right'):
            b=v[k]
            check(b['change']==paired['RC14'][k]-paired[m][k]==sum(b['per_material'].values()),'Native paired difference')
    p=z['second'];raw=p['events']
    by={}
    for k,d in p['survey'].items():
        for arm,g in d.items():
            rows=[t for t in raw if t['roll']==k and t['arm']==arm]
            for n,lim in [('prefix',60),('short',5)]:
                r=[t for t in rows if t['elapsed']<=lim]
                check(len(r)==g[n]['n'],'Active time prefix')
                check(all(total(r,f)==g[n][f]for f in ('inside','strict','tried','same','both','far')),'Active locations')
                check(all(t['same']==t['high']+t['low']for t in r),'Control contribution')
            by.setdefault(arm,[]).extend(t for t in rows if t['within'])
    check(len(raw)==126 and len(by)==6,'Active programs')
    out['field_review']={k:dict(n=len(t),same=total(t,'same'),except_low=total(t,'high'),far=total(t,'far'))for k,t in by.items()}
    views=p['views']
    unique=[]
    out['wide_review']={}
    for method,items in views.items():
        core=[a for a in items if not a['supplement']]
        unique.append([r['case']for r in core])
        check(len(core)==10 and all(t['completed']==sum(u['success']for u in t['geometry'])==len(t['readers'])-1 for t in items),'Remote start accounting')
        for r in items:
            s=r['complete']
            check(s['all4']<=min(s['same'])and max(s['same'])<=s['pos']<=289,'All-view comparison')
            check(s['clear']<=min(s['all4'],s['clean'])and (r['completed']==4 or s['pos']==0),'Unobserved locations')
        out['wide_review'][method]=dict(attempts=total(core,'requested'),views=total(core,'completed'),all_views=sum(t['completed']==4 for t in core),
            registered=sum(bool(t['complete']['pos'])for t in core),response=sum(t['complete']['clear']for t in core))
    check(unique[0]==unique[1],'Review populations')
    b=z['context']
    results=[row['complete']['clear']for row in views['adapt'] if row['case'].endswith('016-00')]
    check(results==[b['original']],'Small and large context mismatch')
    check(len(b['views'])==len(b['all_wide'])==len(b['models'])==4,'Context views')
    check(0<=b['largest']<=b['retained']<=min(b['original'],b['all_with_source'],min(b['all_wide'])),'Retention')
    for r in b['views']:
        check(r['original65']<=r['all4']<=min(r['model'])and max(r['model']+r['reverse'])<=r['geometric']<=289,'Per-model counts')
        check(all(a<=t for a,t in zip(b['all_wide'],r['model'])),'Common marks')
        check(b['registered']<=r['geometric'],'Registered context')
    out['large_context']={k:b[k]for k in ['registered','original','all_wide','retained','largest']}
def audit_third(z,out):
    d=z['third'];q=d['data']['primary'];all_=q['all']
    sites=[r for k,r in q.items()if k.startswith('station')]
    check(len(sites)==12 and len(d['times'])==7,'Third cohort setup')
    out['third']={}
    for name,tm in d['times'].items():
        a=all_[name]
        check(tm['n']==36 and a['total']==360 and a['late']==10*(36-tm['under60']),'Repeated coverage')
        check(all(total([v[name]for v in sites],k)==a[k]for k in a),'Station totals')
        for group,alt in [('inner','outer'),('spacing_only','same_line_new_place'),('over8','close'),('middle','outside')]:
            check(all(q[group][name][k]+q[alt][name][k]==a[k]for k in a),'Station partitions')
        for method,data in d['data'].items():
            for lane,x in data.items():
                r=x[name]
                check(sum(r[k]for k in ('right','wrong','both','none','missing'))==r['total'],'Contact classes')
                check(r['hit']==r['right']+r['both']and r['near_target']+r['near_other']+r['tied']==r['hit']+r['wrong'],'Distance alternatives')
                if 'change_'+name in x:
                    change=x['change_'+name]
                    for key in ('right','wrong','hit','far8'):
                        v=change[key]
                        check(v['delta']==v['gained']-v['lost']==x['joint'][key]-r[key],'Profile effect')
                    t=change['matched'];f=change['transitions']
                    check(t['before']<=t['n']and t['after']<=t['n']and t['after']-t['before']==f['wrong_corrected']-f['lost_to_neighbor'],'Common contacts')
        out['third'][name]=[a[k]for k in ('right','wrong','both','none','missing')]
    check(len(d['corners'])==3 and len({r['station']for r in d['corners']})==1,'Zarr corner')
    for row in d['corners']:
        check(len(row['intersections'])==3*int(row['used']),'Field cube count')
        check(all(0<=n<=128**3 for n in row['intersections']),'Cube intersection')
def audit_reused(z,out):
    d=z['reused']
    rows=d['rows']
    check(len(rows)==len({(r['station'],r['turn'])for r in rows})==42,'Replayed profiles')
    check(all(sum(r['station']==k for r in rows)==3 for k in range(14)),'Three starts per station')
    check(set(d['total'])=={'texture','density','appearance','joint'},'Retrospective arms')
    out['reused']={}
    for k,n in d['total'].items():
        items=[r[k]for r in rows]
        check(all(sum(r[p]for p in ['right','wrong','both','none'])==10 and r['far']<=r['none']+r['wrong'] for r in items),'Replayed denominator')
        check(all(total(items,p)==c for p,c in n.items()),'Replayed total')
        out['reused'][k]=[n[p]for p in ['right','wrong','both','none']]
        if k=='joint':continue
        a=d['paired'][k]
        for key in ['fixed','mistake','recovered','lost','introduced','dropped','shared']:
            check(a[key]==sum(r['diff'][k][key]for r in rows),'Retrospective pairing')
        check(a['right_wrong']==[d['total']['joint'][p]-n[p]for p in ('right','wrong')]==[a['recovered']-a['lost'],a['introduced']-a['dropped']],'Profile changes')
        check(a['fixed']+a['mistake']<=a['shared']<=n['right']+n['wrong'],'Jointly decisive')
def audit_crossings(z,out):
    out['crossings']={}
    for key,n in [('replication',14),('third',12)]:
        tab=z['crossings'][key]
        names=tab['arms']
        check(names==['original','mounted','texture'if n==14 else 'joint'],'Projection arms')
        rows=tab['rows']
        check(len(rows)==n*3 and [(r['station'],r['turn'])for r in rows]==[(i,j)for i in range(n)for j in range(3)],'Projection stations')
        units=[]
        for row in rows:
            for score in row['scores'].values():
                check(len(score['codes'])==len(score['count'])==len(row['separated'])==10,'Line probes')
                check(all((a==0)==(b==4) and a>=0 and 0<=b<=4 for a,b in zip(score['count'],score['codes'])),'Intersection events')
                check(score['area']>=0 and score['nodes']>=0,'Finite surface')
            for j,wide in enumerate(row['separated']):
                count=[row['scores'][k]['count'][j]for k in names]
                codes=[row['scores'][k]['codes'][j]for k in names]
                masks=dict(all=True,separated=wide,common=all(count),common_separated=all(count)and wide,
                     single=max(count)==min(count)==1,single_separated=max(count)==min(count)==1 and wide)
                masks.update({'paired_'+k:bool(count[i]and count[-1])for i,k in enumerate(names[:-1])})
                units.append((masks,codes,row['station']))
        check(set(tab['groups'])==set(units[0][0]),'Projection partition')
        for tag,expected in tab['groups'].items():
            keep=[(codes,i)for masks,codes,i in units if masks[tag]]
            check(len(keep)==expected['n'],'Intersection support')
            for m,k in enumerate(names):
                check(expected['counts'][k]==[sum(c[m]==j for c,i in keep)for j in range(5)],'Projection counts')
                if k==names[-1]:continue
                for event in (0,1):
                    comparisons=[sum((c[-1]==event)-(c[m]==event)for c,i in keep if i==station)for station in range(n)]
                    result=expected['paired'][k][event]
                    check(comparisons==result['stations']and sum(comparisons)==result['net'],'Projection difference')
        out['crossings'][key]=tab['groups']['common']['counts']
def audit_seven(z,out):
    tab=z['sheet7']
    out['seven_marks']={}
    check(len(tab['sites'])==5,'Seven-point rolls')
    for lim,res in tab['result'].items():
        deadline=int(lim)
        check(len(res['all'])==6,'Seven-point arms')
        for m,totals in res['all'].items():
            rows=[r for by in tab['sites'].values()for r in by[m]]
            done=[r for r in rows if r['elapsed']<=deadline]
            check(len({r['id']for r in rows})==len(rows)==totals['jobs']==21 and len(done)==totals['done'],'Trial completion')
            check(total(rows,'points')==totals['points']and total(rows,'remote')==totals['remote'],'Hidden bands')
            for k in ('hit','aligned','distant','seen','read','measured','inverse','inverse4','inverse8'):
                check(total(done,k)==totals[k]and totals[k]==sum(y[m][k]for y in res['by'].values()),'Band coverage')
            check(totals['points']-totals['seen']==totals['absent'] and totals['hit']+totals['over8']<=totals['points'],'Band omissions')
            check(all(0<=r['aligned']<=r['hit']<=r['seen']<=r['points'] and r['distant']<=min(r['remote'],r['hit'])for r in rows),'Band membership')
            if deadline==60:out['seven_marks'][m]={k:totals[k]for k in ['done','hit','points','aligned','distant','remote','absent']}
        for k,c in res['differences'].items():
            a,b=k.split('-');m=c['full_shared']
            check(c['delta']==sum(c['rolls'])==res['all'][a]['hit']-res['all'][b]['hit'],'Roll effects')
            check(m['common']<=m['target'] and max(m['A'],m['B'])<=m['common'] and m['A']-m['B']==m['gains']-m['losses'],'Matched locations')
def audit_shell(z,out):
    d=z['shell'];out['inpaint']={}
    check(len(d['rows'])==63,'Gap trial size')
    a=d['agreement']
    check(a['earlier']!=a['subsequent']and len(a['rows'])==21,'Solver versions')
    check(sorted(t['id']for t in a['rows'])==list(range(21)),'Missing version test')
    for t in a['rows']:
        check(t['coordinate_differences']==t['largest']==0 and t['ct_equal']and t['score_abs']==0,'Geometry or CT changed')
        check(all(t['replay'][k]==0 for k in ['valid','scores','dense']),'Preprocessing or inference mismatch')
    out['version_check']=dict(sites=len(a['rows']),p4_compared=len(a['rows'])*1521,disagreements=0)
    for m in d['plots']['60']:
        rows=[r for r in d['rows']if r['method']==m]
        check(len({r['id']for r in rows})==21 and len({r['roll']for r in rows})==5,'Interior gap sites')
        for r in rows:
            check(r['visited']in (0,1521) and r['right']+r['far']<=r['visited'] and r['right2']<=6241,'Interior points')
            check(bool(r['strict'])==bool(r['cells'] and r['full'] and r['measured']and r['ink']),'Whole area criterion')
        for lim in ('5','60','all_started'):
            t=d['plots'][lim][m]
            active=[r for r in rows if not r['skipped']and (lim=='all_started'or r['elapsed']<=int(lim))]
            check(t['started']==len(active),'Cutoff')
            for k in ('visited','strict','right','right2','far','measured','full','cells','ink'):
                check(total(active,k)==t[k],'Outcome at time limit')
            if t['visited']:check(abs(total(active,'sq')/t['visited']-t['rmse']**2)<1.e-6,'Squared distance')
        out['inpaint'][m]={k:d['plots']['60'][m][k]for k in ('started','visited','strict','right','right2','far')}
def audit_orders(z,out):
    q=z['order_panel']
    check(len(q)==7 and sum(len(r['by_chart'])for r in q.values())==17,'Order panel size')
    out['order_panel']={}
    for k,g in q.items():
        a=g['results'];full=a['four']['full']
        charts=list(g['by_chart'].values())
        check(total(charts,'positive')==full['positive']and total(charts,'negative')==full['negative'],'Judged pixel totals')
        for x in a.values():
            for mode,t in x.items():
                check(0<=t['tp']<=t['positive'] and t['worst']<=t['fp']<=t['budget']==t['negative']//100,'Paired background')
                if mode in ('full','interior'):check(t['fp']==t['budget'],'Unbalanced comparison')
        for c in charts:
            for key in ('four','transfer'):
                methods=c['methods'][key]
                check(methods['orders']in [[0],[1],[0,1]]and methods['probes']in (0,4),'Pilot selection')
                if not methods['probes']:check(methods['orders']==[0,1],'Insufficient evidence')
        out['order_panel'][k]=[a[n]['full']['tp']for n in ('four','pilot','four_sep','transfer','transferpilot','final')]
    for arm in ('four','pilot','transfer','transferpilot','final'):
        check(sum(t['cost'][arm]['views']for t in q.values())==90,'Scheduled views')
def audit_wide(z,out,destination='RC14'):
    data=z['wide']['study'];out['wide_rays']={}
    methods=['Wide','Relay','RC14']+(['mixed','direct']if destination=='direct'else[])
    fields=['target','wrong','unknown','missing']
    for group,n,count in [('original',13,831),('additional',19,1192),('also_fit_51',11,0),('validation_51',8,0)]:
        rec=data[group]
        if count:rows=rec['regions']
        else:
            rows=[q for q in data['additional']['regions']if q['train51']==(group=='also_fit_51')]
            count=total(rows,'n')
        check(len(rows)==n and total(rows,'n')==count,'Wide ray input population')
        show=out['wide_rays'][group]={}
        for method in methods:
            check(abs(sum(q['elapsed'][method]for q in rows)-rec['seconds'][method])<1.e-6,'Wide clocks')
        for key in ['full','outer','shared','shared_outer']:
            table=rec['groups'][key]
            if key in ('outer','full','shared_outer'):show[key]={}
            check(len({u['n']for u in table.values()})==1,'Unequal lattice')
            for method in methods:
                report=table[method]
                parts=[q['results'][key][method]for q in rows]
                check(report['traces']==count and report['affected']<=count,'Trace denominator')
                check(sum(report[k]for k in fields)==report['n'],'Unclassified positions')
                check(report['target60']+report['wrong60']<=report['eligible60']<=report['n'],'Available at 60 seconds')
                check(all(total(parts,k)==report[k]for k in parts[0]),'Region totals')
                for part,r in zip(parts,rows):
                    check(part['traces']==r['n']and 0<=part['ontime']<=r['n'],'Unscored guides')
                    check((part['ontime']==r['n'])==(r['elapsed'][method]<=60),'Last time')
                    check(part['n']==sum(part[k]for k in fields),'Region partition')
                    change=r['results'][key+'_switch'][method]
                    for i,col in enumerate(fields):
                        check(sum(change[str(i)+str(j)]for j in range(4))==part[col],'Transition rows')
                        check(sum(change[str(j)+str(i)]for j in range(4))==r['results'][key][destination][col],'Transition columns')
                shifts=report['switches']
                for name,value in shifts.items():
                    check(value==sum(q['results'][key+'_switch'][method][name]for q in rows),'Raw change counts')
                check(report['wrong']-table[destination]['wrong']==sum(shifts['1'+s]-shifts[s+'1']for s in '023'),'Net wrong')
                for name,val in report['delta'].items():
                    changes=[r['results'][key][destination][name]-q[name]for q,r in zip(parts,rows)]
                    check(sum(changes)==val['net']and sum(v>0 for v in changes)==val['positive']and sum(v<0 for v in changes)==val['negative'],'Paired difference')
                if key.startswith('shared'):
                    check(report['missing']==0 and report['n']<=rec['groups']['outer'if key.endswith('outer')else 'full'][method]['n'],'Measured intersection')
                if key in show:
                    show[key][method]={k:report[k]for k in ('n','target','wrong','unknown','missing','ontime','target60','wrong60')}
    for plan in z['wide']['dev'].values():
        for i in [0,1]:check(len({sum(v[i])for v in plan.values()})==1,'Development support')
def audit_queue(z,out):
    out['trace_review']={}
    for k,part in z['queue']['results'].items():
        study=z['wide']['study'][k]
        check(len(part['regions'])==len(study['regions']),'Review region count')
        check(len(part['seconds'])==3 and min(part['seconds'])>0,'Review timing')
        for arm,stat in part['metrics'].items():
            full=study['groups']['full'][arm]
            check((stat['n'],stat['affected'],stat['contacts'])==(full['traces'],full['affected'],full['wrong']),'Reviews must share the original trace')
            check(round(stat['n']*.2)==stat['queued'],'Review fraction')
            for counts in stat['found'].values():
                check(0<=counts['ap']<=1 and counts['exact']<=counts['grid4']<=counts['grid8']<=counts['traces']<=stat['queued'],'Queue hit limits')
                check(counts['exact']<=counts['xyz8']<=counts['traces']<=counts['contacts']<=stat['contacts'],'Location sanity')
        for name,y in part['positions'].items():
            for percent,q in y.items():
                check(q['n']==round(part['points']*int(percent)/100)and q['other']+q['target']<=q['eligible']<=q['n'],'Review vertex support')
        out['trace_review'][k]=part['metrics']['Relay']['found']
def audit_flat(z,out):
    t=z['flat'];f=t['control'];nets=t['networks']
    check(f['values']==f['patches']*17*128*128 and not f['different']and f['maximum']==0 and t['hann_identical'],'Exact normalization')
    check(set(nets)==set('seed42 seed43 seed44 villa42 villa43'.split()),'Missing control networks')
    for r in nets.values():
        check(r['state']=='model' and r['n']>0 and 0<=r['mean']<=r['maximum']<1.e-5,'FP32 checkpoint comparison')
        check(r['half_different']==0 and 0<=r['accelerated_mean']<=r['accelerated_max'] and 0<=r['accelerated_half_changes']<=r['n'],'Half precision threshold count')
    values=list(nets.values())
    out['villa_check']=dict(values=f['values'],outputs=total(values,'n'),max_float=max(r['maximum']for r in values),
      max_half=max(r['accelerated_max']for r in values),byte_float=total(values,'byte_different'),crossed_half=total(values,'accelerated_half_changes'))
    aj=t['aj']['checks']
    check(len(aj)==3 and all(e['n']==2*512*512 and e['fp32']['maximum']<1.e-5 and not e['fp32']['threshold']for e in aj),'AJ test')
    out['aj_check']=dict(n=total(aj,'n'),fp32=max(e['fp32']['maximum']for e in aj),fp16=max(e['fp16']['maximum']for e in aj),
          changed=sum(e['fp16']['threshold']for e in aj))
def audit_revisions(z,out):
    d=z['proposals']
    cfg=d['config']
    check(cfg['primary']==z['atlas']['source'] and cfg['direct']==z['direct']['source'] and cfg['per_roll']==7,'Revisions provenance')
    check(len(d['objects'])==9 and [r['roll']for r in d['objects']]==[r['roll']for r in z['atlas']['charts']],'Missing object')
    output=out['revisions']={}
    for group,objects in [('open',d['objects'][:7]),('comparison',d['objects'][7:]),('all',d['objects'])]:
        summary=output[group]={}
        for band,methods in d['groups'][group].items():
            summary[band]={}
            for method,r in methods.items():
                cases=[t['methods'][method]for t in objects]
                check(r['completed']==sum(c['seconds']+c['previous']<=60 for c in cases) and r['skipped']==total(cases,'skipped'),'Revision time')
                check(all(len(set(c['selected']))==len(c['selected'])==7 and min(c['selected'])>=0 and max(c['selected'])<36 for c in cases),'Review slots')
                check(abs(total(cases,'seconds')-r['seconds'])<1.e-5 and abs(total(cases,'previous')-r['initial'])<1.e-5,'Clock sum')
                for name,key in [('ranked','rank'),('schedule','first7')]:
                    q=r[name]
                    parts=[m['results'][band][key]for m in cases]
                    check(q['selected']==7*len(objects)and q['attempted']==36*len(objects),'Review population')
                    for k,v in q.items():
                        if type(v)==dict:check(all(total([c[k]for c in parts],a)==n for a,n in v.items()),'Strip totals')
                        else:check(total(parts,k)==v,'Action total')
                    first=q['prior'];after=q['after']
                    check(q['exact']<=min(q['found'],q['measurable'])and q['found']<=q['selected'],'Review locations')
                    check(first['missing']==after['missing']and first['cells']==after['cells'],'Lost trace support')
                    check(q['better']-q['worse']==after['strict95']-first['strict95'],'Review gains')
                    check(q['fixed']+q['unknown']-q['introduced']==first['other']-after['other'],'Review contacts')
                for k,t in r['random_changes'].items():
                    check(t['observed']==r['ranked']['after'][k]-r['ranked']['prior'][k] and 0<=t['equal_or_better']<=1,'Null distribution')
                choice=r['ranked']
                summary[band][method]=[choice['prior']['strict95'],choice['after']['strict95'],choice['better'],choice['worse'],
                   choice['prior']['other'],choice['after']['other'],choice['exact'],r['skipped'],r['completed']]
def audit_fast(z,out):
    t=z['clock'];first=z['wide']
    check(t['version']['control']==first['sealed']and t['setup']['samples']['samples']>1000000,'Changed control')
    target={}
    audit_wide({'wide':{'dev':{},'study':t['study']}},target)
    for method,v in t['parity'].items():
        check(v['traces']==2023 and v['identical']<=2023 and min(v['changed'],v['different_support'],v['maximum'])>=0,'Parity count')
        if v['identical']==2023:
            check(not v['changed']and not v['maximum']and not v['different_support'],'Unexpected output shift')
            for k,study in t['study'].items():
                for band,items in study['groups'].items():
                    before=first['study'][k]['groups'][band][method]
                    check(all(items[method][q]==before[q]for q in ['n','target','wrong','unknown','missing','affected']),'Same trace changed classifications')
    out['rapid_timing']={k:{m:[round(t['study'][k]['seconds'][m],3),r['target60'],r['wrong60'],r['ontime']]
        for m,r in group['outer'].items()}for k,group in target['wide_rays'].items() if k in ['original','additional']}
def audit_atlas(d,out,tag):
    objects=d['charts'];keys=[q['roll']for q in objects]
    check(len(set(keys))==len(keys)==9 and keys[-2:]==['PHerc0846A','PHerc0846B'],'Changed scrolls')
    check([q['site']for o in objects for q in o['sites']]==list(range(54)),'Missing or repeated trial')
    base=out[tag]={}
    for part,rows in [('open',objects[:7]),('comparison',objects[7:]),('all',objects)]:
        bases=base[part]={}
        for band in ('outer','full'):
            rec=d['groups'][part][band];pop=rec['population']
            group=[q['stats'][band]for q in rows]
            for p,g in zip(rows,group):
                sites=[t['stats'][band]for t in p['sites']]
                check(len(sites)==6 and all(total([v['population']for v in sites],k)==g['population'][k]for k in pop),'Six-site trial')
                for m,r in g['results'].items():
                    ss=[j['results'][m]for j in sites]
                    check(all(total(ss,k)==r[k]for k in r)and all((j['strict95']==6)==bool(j['all_six'])and j['traces']==6 for j in ss),'Site total or whole strip')
                    check(r['traces']==36 and (p['time'][m]<=60.)==(r['ontime']==36),'Short clock')
            check(all(total([g['population']for g in group],k)==pop[k]for k in pop),'Ray population')
            check(pop['shared_dual']<=pop['dual']<=pop['target']<=pop['possible'] and pop['shared']<=pop['target'],'Pair support')
            grade=bases[band]={}
            ref=rec['results']['RC14']
            for m,r in rec['results'].items():
                groups=[g['results'][m]for g in group]
                check(all(total(groups,k)==r[k]for k in r),'Paired arm totals')
                check(r['missing']+r['target']+r['other']<=pop['target'] and r['other']+r['dual_target']+r['dual_missing']<=pop['dual'],'Surface identity')
                check(r['hit2']<=r['target']and r['shared_target']+r['shared_other']<=pop['shared'] and r['shared_dual_target']+r['shared_other']<=pop['shared_dual'],'Measured intersection')
                check(r['target60']+r['other60']+r['missing60']<=r['attempted60']<=pop['target'],'Within budget')
                check(r['strict99']<=r['strict95']<=r['strict90']<=r['traces']and r['strict95_60']<=min(r['ontime'],r['strict95']),'Strip thresholds')
                check(r['intact60']<=r['intact']<=r['cells']and 2*r['strict95']<=min(r['spans'],r['assessed_sides']),'Connected surface')
                for name in ('wrong_traces','strict95','strict95_60'):
                    check(ref[name]-r[name]==r[name+'_gain']-r[name+'_loss'],'Changed strip counts')
                counts=[r['dual_target'],r['other'],pop['dual']-r['dual_target']-r['other']-r['dual_missing'],r['dual_missing']]
                for i,v in enumerate(counts):
                    check(sum(r['move'+str(i)+str(j)]for j in range(4))==v,'Old surface matrix')
                    check(sum(r['move'+str(j)+str(i)]for j in range(4))==sum(ref['move'+str(j)+str(i)]for j in range(4)),'New surface matrix')
                for metric,st in rec['paired'][m].items():
                    delta=[g['results']['RC14'][metric]-g['results'][m][metric]for g in group]
                    check(sum(delta)==st['delta']and st['without_one']==[sum(delta)-max(delta),sum(delta)-min(delta)],'Paired area difference')
                grade[m]=[r[q]for q in ('target60','other60','strict95_60','target','other','strict95','wrong_traces','move10')]
def audit_active(d,out):
    cfg=d['config'];keys=cfg['objects'];arms=cfg['arms'];rows=d['counts']
    check(len(keys)==9 and len(arms)==7 and cfg['budget']==60,'Changed reading task')
    for k,roll in rows.items():
        for arm,s in roll.items():
            check(len(s)==6 and [v['id']for v in s]==list(range(6*keys.index(k),6*keys.index(k)+6)),'Missing chart')
            check(all(v['t']>0 and v['same']<=min(v['tried'],v['both'])<=v['focus'] and v['tried']<=v['strict'] for v in s),'Invalid claim')
            check(all(b['t']>a['t']for a,b in zip(s,s[1:]))and all(q['raw']==t['raw']for q,t in zip(s,roll['rc14'])),'Different CT or nonmonotonic run')
        check(d['paired']['v5'][k]['shared']==total(roll['rc14'],'starts'),'Different v5 search centers')
    out['atlas_read']={}
    for part,units in [('targets',keys[:7]),('comparison',keys[7:]),*[(k,[k])for k in keys]]:
        summary={}
        for m in arms:
            batch=[v for k in units for v in rows[k][m]]
            ref=d['results'][part][m]
            check(abs(sum(rows[k][m][-1]['t']for k in units)-ref['seconds'])<1.e-6,'Read times')
            for name,subset in [('full',batch),('ontime',[q for q in batch if q['t']<=60])]:
                y=ref[name]
                check(y['sites']==len(subset)and y['peak']==max((v['big']for v in subset),default=0),'Tile support')
                check(y['sites_with_support']==sum(v['same']>0 for v in subset),'Chart repeatability')
                check(all(y[t]==total(subset,t)for t in y if t not in ('peak','sites','sites_with_support')),'Observed-site totals')
            summary[m]=[ref['ontime'][t]for t in ('sites','same','both','far','nonempty','peak')]
        if len(units)>1:out['atlas_read'][part]=summary
def audit_readers(d,out):
    rows=d['compare']['checks']
    check(len(rows)==3 and len({q['input']for q in rows})==3 and all(q['n']==524288 for q in rows),'AJ reference volume')
    fp32=[q['fp32']for q in rows]
    fp16=[q['fp16']for q in rows]
    check(all(q['threshold']==0 and 0<=q['mean']<=q['maximum']<1.e-4 for q in fp32),'AJ reference mismatch')
    out['aj_parity']=dict(pixels=total(rows,'n'),max_fp32=max(q['maximum']for q in fp32),changes_fp16=total(fp16,'threshold'))
    def validate(v,p,n,full=True):
        check(v['positive']==p and v['negative']==n and v['budget']==n//100,'Scoring population')
        check(0<=v['covered']<=p+n and 0<=v['tp']<=p and 0<=v['worst']<=v['fp']<=v['budget'],'Scoring limits')
        check(v['tp']+v['fp']<=v['covered']and 0<=v['fp50']<=n and 0<=v['tp50']<=p,'Impossible positives')
        if full:check(v['covered']==p+n and v['fp']==n//100,'Common budget')
    dev=d['dev']
    check(len(dev)==7,'Development objects')
    for group,b in dev.items():
        for s in b.values():validate(s,b['four']['positive'],b['four']['negative'])
    out['labelled_development']={m:[sum(v[m][j]for v in dev.values())for j in ['tp','fp']]for m in ('four','order','automatic')}
    if 'texture'in d:
        t=d['texture'];a=t['measured']['new'];b=t['measured']['past']
        check(sum(t['comparisons'].values())==a*b+a*(a-1)//2,'CT texture pairs')
        check(len(t['described'])==a+b and len(t['controls'])==24,'Control population')
        check(all(v['inliers']>=6 and v['r']>.5 for v in t['controls']if v['ok']),'Overlap control')
        out['texture_control']=dict(found=sum(v['ok']for v in t['controls']),given=len(t['controls']),
            potential=len(t['matches']),accepted=sum(v['repeated']for v in t['matches']),sparse=len(t['sparse']),**t['comparisons'])
    if 'scores'not in d:return
    cfg=d['version']
    table=d['scores']['groups']
    check(cfg['checkpoint']==d['compare']['checkpoint']and cfg['budget']==60 and len(cfg['arms'])==9,'Reader version')
    exclusions=d['exclusions']
    check(len(table)==4 and len(exclusions)==17 and sum(len(t['rows'])for t in exclusions.values())==65,'New-site counts')
    if 'flip'in d:
        tests=d['flip']['results']
        check(d['scores']['seal']==d['flip']['config']['reference']and set(tests)==set(exclusions),'Inconsistent reversal study')
        for name,r in tests.items():
            info=exclusions[name]
            check(r['group']==info['group']and set(r['changes'])=={v['uid']for v in info['rows']},'Missing reversal')
            check(all(0<=r['changes'][v['uid']]['threshold']<=r['changes'][v['uid']]['pixels']==v['measured']for v in info['rows']),'Measured supports')
        votes=[v for r in tests.values()for v in r['leave_one_out'].values()]
        cells=[v for r in tests.values()for v in r['changes'].values()]
        out['reversal']=dict(order=total(tests.values(),'order'),depth=total(tests.values(),'choices'),charts=len(tests),
             maximum=max(v['priority_max']for v in cells),pixels=total(cells,'pixels'),flips=total(cells,'threshold'),
             omissions=len(votes),order_changed=sum(not v['order']for v in votes),depth_changed=sum(v['depth']is False for v in votes))
    result=out['labelled_new']={}
    for name,group in table.items():
        book=group['charts']
        check(set(book)=={k for k,v in exclusions.items()if v['group']==name},'Mixed target')
        p=n=tiles=0
        for k,chart in book.items():
            v=exclusions[k]
            check(v['kind']==chart['kind']and (v['kind']=='prediction')==name.endswith('-proxy'),'Mixed reference provenance')
            w=chart['windows']
            check(set(w)=={i['uid']for i in v['rows']},'Window ids')
            for i in v['rows']:
                r=w[i['uid']]
                skip=bool(i['overlap'] or i['context_overlap'] or not i['measured'] or v['old'])
                check(r['excluded']==skip and (not skip or r['used']==0)and r['measured']==i['measured'],'Overlap exclusions')
                check(0<=r['positive']<=r['used']<=r['measured']<=384**2,'Reference support')
            pos=total(w.values(),'positive');neg=total(w.values(),'used')-pos
            p+=pos;n+=neg;tiles+=len(w)
            for k0,row in chart['methods'].items():validate(row['chart'],pos,neg)
            for m in ('order','automatic'):
                t=chart['methods'][m];decision=t['choice']
                check(t['orders']==decision['orders']and t['orders']==chart['methods']['order']['orders'],'Order changed')
                sd=decision['sigma'];q=decision['p99']
                want=[0,1]
                if sd is not None:
                    i=int(sd[1]>sd[0])
                    if sd[i]>1.05*sd[1-i]and q[i]>q[1-i]:want=[i]
                check(want==t['orders'],'Invalid chart decision')
                if m=='order':check(not decision['depth'],'Unexpected offset')
                else:
                    check(set(decision['depth'])==set(map(str,want)),'Unexpected order')
                    for info in decision['depth'].values():
                        bias=info['dispersion']
                        use=bool(bias and max(bias['joint'][1:])>bias['joint'][0])
                        targets=[0,0]
                        if use:
                            for ix,s in enumerate(bias['individual']):
                                if s.count(max(s))==1:targets[ix]=[0,-2,2][s.index(max(s))]
                        check(info['enabled']==use and info['offsets']==targets,'Offset selection changed')
        check(p+n==group['scored']and p==group.get('positives',0),'Window denominator')
        result[name]=dict(positive=p,negative=n,tiles=tiles,arms={})
        for method,c in group['cost'].items():
            check(c['seconds']>0 and c['views']==tiles and 0<=c['under5']<=c['under60']<=tiles,'Timing mismatch')
            if not p+n:continue
            vals=group['results'][method]
            validate(vals['full'],p,n)
            for t in ('5','60'):
                validate(vals[t],p,n,vals[t]['complete'])
                if vals[t]['complete']:check(all(vals[t][f]==vals['full'][f]for f in ('tp','fp','worst')),'Incomplete timed total')
            for k,ch in book.items():
                a=ch['methods'][method]['chart']
                validate(vals['omit'][k],p-a['positive'],n-a['negative'])
            if method in group.get('by_source',{}):
                b=group['by_source'][method]
                parts=[book[nm]['methods']for nm in b['sources']]
                check([q[method]['chart']['tp']-q['four']['chart']['tp']for q in parts]==b['difference'],'Source change')
                check(abs(sum(dx/q['four']['chart']['positive']for dx,q in zip(b['difference'],parts))/len(parts)-b['mean'])<1.e-10,'Source-balanced difference')
            result[name]['arms'][method]=[vals['full'][f]for f in ('tp','fp','worst')]+[vals['60']['tp'],round(c['seconds'],3)]

def audit_remote(d,first,out,short=None):
    check(d['seal']==first['seal']and len(d['arms'])==4,'Independent recheck source')
    cases=d['cases']
    balance={}
    for name,r in cases.items():
        tag=r['tag'];role=tag['role'];views=r['views'];c=r['complete'];k=tag['roll']
        if short is None:rows=first['counts'][k][tag['arm']]
        else:
            check(tag['clock']in ('short','joint')and short['seal']==d['earlier'],'Wrong recheck clock')
            rows=(short['counts']if tag['clock']=='short'else first['runs'])[k][tag['arm']]
            check((role=='short')==(tag['clock']=='short'),'Short arm mismatch')
        chart=next(q for q in rows if q['id']==tag['uid'])
        check(tag['stable']<=chart['same'] and tag['area']<=chart['big']and tag['ontime']==(chart['t']<=60),'Recheck selection')
        check(views[0]['j']==-1 and len({v['j']for v in views})==len(views)<=5,'Remote coverage')
        check(role in ('low','primary','other','short')and (role=='low')==(tag['group']=='low'),'Mixed control')
        check(0<=c['clean']<=c['pos']<=289 and c['pos']<=min(t['available']for t in views),'Physical support')
        check(0<=c['largest']<=c['allchecks']<=c['clear']<=c['all4']<=min(c['same'])and c['clear']<=c['clean'],'Overstated candidate')
        check(c['allchecks']<=min(r['confirmed'])and c['allchecks']<=c['short_in_order']<=tag['stable'],'Short verification')
        if len(views)<5:check(c['pos']==0 and not any(c['same']),'Missing view')
        for j,v in enumerate(r['confirmed']):
            check(c['allchecks']<=v<=c['same'][j]<=min(t['same'][j]for t in views),'Reader intersection')
            check(0<=c['opposite'][j]<=min(t['opposite'][j]for t in views),'Opposite order')
        bins=balance.setdefault(role,dict(cases=0,full=0,stable=0,registered=0,clean=0,all4=0,allchecks=0))
        bins['cases']+=1;bins['full']+=int(len(views)==5);bins['stable']+=tag['stable'];bins['registered']+=c['pos']
        for key in ('clean','all4','allchecks'):bins[key]+=c[key]
    check(len(d['missing'])+balance.get('primary',{}).get('cases',0)==9,'All objects')
    out['distant_starts']=balance
    if 'wide'in d:
        result=out['distant_wide']={}
        for item in d['wide']:
            n=item['name'];stats=item['result'];original=cases[n]
            check(original['tag']['role']!='low' and stats['prior']==original['confirmed'],'Wide location')
            check(0<=stats['largest']<=stats['allchecks']<=stats['earlier']==original['complete']['allchecks'],'Large context')
            check(stats['clear']<=stats['eligible']<=289 and len(item['views'])<=4,'Wide support')
            check(all(0<=t<=min(p,c) for t,p,c in zip(stats['complete'],stats['prior'],stats['clean'])),'Incompatible intersection')
            result[n]=stats
def audit_panels(z,out):
    import statistics
    c=z['version'];marks=c['counts'];methods=c['algorithms'];scores=z['scores']
    names=z['sites']
    check(marks==[6,3,12]and methods==['direct','depth','slope','RC14','Half']and c['seconds']==60,'Schedule')
    check({k:r['n']for k,r in names.items()}==dict(PHerc0009B=56985,PHerc0500P2=294062,PHerc0841=171434),'Panel sites')
    keys={k+'/'+m+str(n)for k in names for m in methods for n in marks}
    check(keys==set(scores)==set(z['items']),'Incomplete large panel study')
    controls=z['controls']
    check(len(controls)==6 and total(controls,'n')==536574 and total(controls,'flips')==0 and
          max(t['maximum']for t in controls)<2.e-5,'V4 parity check')
    summary=out['panels']={}
    for n in marks:
        sheet=summary[str(n)]={}
        for method in methods:
            by_object={}
            for k,site in names.items():
                tag=k+'/'+method+str(n);r=scores[tag]
                elapsed=r['seconds'];receipt=z['items'][tag]
                check(receipt['object']==k and receipt['count']==n and receipt['method']==method and
                    0<elapsed==receipt['seconds'] and r['accepted']==('failure'not in receipt)
                    and r['on_time']==(elapsed<=60 and r['accepted']),'Export time')
                if r['accepted']:
                    check(receipt['mesh']['max_error']<=.02 and receipt['mesh']['components']==1,'Detached guide')
                check(r['n']==site['n']and 0<=r['observed']<=r['n']and r['ink']==scores[k+'/slope6']['ink'],'Unequal reference')
                prev=(0,0,0)
                for depth in ['2','4','8']:
                    t=r['metrics'][depth]
                    check(t['reached']==t['positive']+t['blank']and prev[0]<=t['reached']<=r['observed']and
                       prev[1]<=t['positive']<=r['ink']and prev[2]<=t['area_mm2']and
                       0<=t['largest_mm2']<=t['area_mm2']+1.e-8 and 0<=t['both_reached']<=t['crossing_pairs'],'Panel metric')
                    if r['ink']:check(0<=t['ap_reached']<=t['positive']/r['ink']+1.e-8,'Coverage-weighted AP')
                    prev=(t['reached'],t['positive'],t['area_mm2'])
                v=r['metrics']['4'];f=r['far']
                check(0<=f['hits']<=v['reached']and f['n']<=r['n'] and f['positive']<=v['positive'] and f['ink']<=r['ink'],'Off-mark')
                by_object[k]=dict(seconds=elapsed,on_time=int(r['on_time']),n=r['n'],ink=r['ink'],seen=r['observed'],
                    hits=v['reached'],positive=v['positive'],area=v['area_mm2'],largest=v['largest_mm2'],
                    ap=v['ap_reached'],far=f['n'],far_hits=f['hits'],crossing=v['both_reached'],possible=v['crossing_pairs'],
                    hit2=r['metrics']['2']['reached'],hit8=r['metrics']['8']['reached'])
            rows=list(by_object.values())
            t={name:total(rows,name)for name in rows[0]if name!='ap'}
            t['macro_ap']=statistics.mean(v['ap']for v in rows if v['ap']is not None)
            for key in ('hits','area','positive','largest'):t[key+'60']=sum(v[key]*v['on_time']for v in rows)
            t['panels']=by_object
            sheet[method]=t
def audit_recto(d,out):
    charts=d['charts'];cfg=d['config'];edits=d['edits'];review=d['review']
    arms=cfg['methods']
    check(len({r['roll']for r in charts})==len(charts)==len(edits)==9,'Second-panel sample')
    check(len(arms)==11 and cfg['budget']==60 and review['proposals']==7,'Second-panel protocol')
    check(d['primary']==review['geometry']and len(review['methods'])==6,'Review linkage')
    check([a['roll']for a in charts]==[a['roll']for a in edits],'Unmatched revisions')
    summary=out['recto']={}
    for band in ('full','outer','central'):
        report=summary[band]={}
        for group,sl in [('all',slice(None)),('open',slice(7)),('comparison',slice(7,None))]:
            ref=d['groups'][group]
            b=ref['stats'][band]
            data=[q['stats'][band]for q in charts[sl]]
            for k,v in b['population'].items():check(v==sum(q['population'][k]for q in data),'Ray count')
            check(set(b['results'])==(set(arms)if band=='central'else set(arms)-{'Native'}),'Span')
            for m,t in b['results'].items():
                chunk=[r['results'][m]for r in data]
                for f,val in t.items():check(val==total(chunk,f),'Pooled '+f)
                for row,site in zip(chunk,data):
                    u=site['population'];new=site['results']['RC14']
                    check(row['traces']==36 and row['ontime']<=36 and row['target60']<=row['target'],'Study size')
                    check(row['strict95']+row['strict95_gain']-row['strict95_loss']==new['strict95'],'Strip transitions')
                    check(row['strict95']+row['wrong_traces']<=36,'Competing strip called intact')
                    check(0<=row['hits']<=row['common']<=u['target'] and 0<=row['new_hits']<=row['common'],'Paired target')
                    check(0<=row['wrong']<=row['paired']<=u['dual'] and 0<=row['new_wrong']<=row['paired'],'Paired other')
                    transitions=[[row[f'move{i}{j}']for j in range(4)]for i in range(4)]
                    check(sum(map(sum,transitions))==u['dual'] and sum(transitions[1])==row['other']
                         and sum(s[1]for s in transitions)==new['other'],'Dual-sheet counts')
                    check(sum(transitions[0])==row['dual_target']and sum(s[0]for s in transitions)==new['dual_target'],
                          'Target class counts')
                    check(sum(sum(s[:3])for s in transitions[:3])==row['paired'],'Shared dual support')
                    check(row['intact']<=row['cells']and row['dual_missing']<=row['missing'],'Coverage loss')
                for k,u in b['paired'][m].items():
                    if k.startswith('same_'):
                        f=k[5:]
                        v=[q['new_'+f]-q[f]for q in chunk]
                    else:v=[q['results']['RC14'][k]-q['results'][m][k]for q in data]
                    check(sum(v)==u['delta']and sum(q>0 for q in v)==u['positive']and sum(q<0 for q in v)==u['negative'],'Paired net')
                    check([sum(v)-max(v),sum(v)-min(v)]==u['without_one'],'Leave one out')
                    if group=='all':
                        w=v[:7]+[sum(v[7:])]
                        check(sum(q>0 for q in w)==u['group_wins']and sum(q<0 for q in w)==u['group_losses'],'0846 sensitivity')
                s=ref['timing'][m]
                check(math.isclose(sum(q['seconds'][m]for q in charts[sl]),s['seconds']),'Paid time')
                if group=='all':
                    report[m]=dict(seconds=round(s['seconds'],2),**{k:t[k]for k in ('traces','target','other','wrong_traces','strict95','missing','intact','move10','move01')})
        report['support']=d['groups']['all']['stats'][band]['population']
    changes=out['recto_edits']={}
    for m in review['methods']:
        summary=d['groups']['all']['revisions'][m]
        sites=[r['methods'][m]for r in edits]
        check(total(sites,'nin60')==summary['ontime']and summary['selected']==63,'Proposal time')
        check(math.isclose(total(sites,'seconds'),summary['review']),'Review duration')
        for t in sites:
            scores=t['ranking_scores']
            order=sorted(range(36),key=lambda j:(-scores[j],j))[:7]
            check(len(scores)==36 and order==t['selected']==[q['slot']for q in t['proofs']],'Frozen priority')
            check(t['skipped']==sum(not t['feasible'][j]for j in order),'Ineligible edits')
            check(sum(q['t']+t['previous']<=60 for q in t['proofs'])==t['nin60'],'Time from trace start')
            for band in ['outer','full']:
                for code,record in t['results'][band].items():
                    a,b=record['prior'],record['after']
                    check(a['missing']==b['missing']and a['cells']==b['cells'],'Edit changed support')
                    check(a['strict95']+record['better']-record['worse']==b['strict95'],'Better and worse')
                    check(a['other']-record['fixed']-record['unknown']+record['introduced']==b['other'],'Contacts after edits')
                    if code=='rank':check(record['selected']==7,'Queue size')
        for band in ['outer','full']:
            scores=summary[band]
            for what in ('rank','apply_all','first7'):
                q=scores[what]
                blocks=[t['results'][band][what]for t in sites]
                for k,v in q.items():
                    if isinstance(v,dict):check(all(sum(b[k][f]for b in blocks)==z for f,z in v.items()),'Aggregated edit')
                    else:check(v==total(blocks,k),'Edit count')
            for field,value in scores['random'].items():
                diff=lambda s:s['after'][field]-s['prior'][field]
                check(value['net']==diff(scores['rank'])and math.isclose(value['expected'],7*diff(scores['apply_all'])/36),
                     'Random seven expected net')
        q=summary['full']['rank']
        changes[m]=dict(in_time=summary['ontime'],better=q['better'],worse=q['worse'],fixed=q['fixed'],
          introduced=q['introduced'],unresolved=q['unknown'],net=q['after']['target']-q['prior']['target'])

def audit_joint(d,out):
    keys=d['order'];runs=d['runs'];whole=d['comparisons']['all']
    check(len(keys)==9 and set(keys)==set(runs)and len(whole)==9,'Paired read size')
    check(len(d['parity'])==81 and all(v['checks']==36 and v['max_delta']==0 for v in d['parity'].values()),'Cross-run geometry')
    report=out['joint']={}
    for m,g in whole.items():
        entries=[]
        for k in keys:
            rows=runs[k][m];last=0.
            check(len(rows)==6,'Six charts per scan')
            for i,q in enumerate(rows):
                u=runs[k]['RC14'][i]
                check(all(q[k0]==u[k0]for k0 in ('raw','pilot','starts','strict','high','tried','id')),'Same initial reading')
                check(q['same']<=min(q['tried'],q['both'])<=q['focus']and q['both_grids']<=q['starts'],'Repeated detections')
                check(len(q['trials'])==6,'Trace count')
                for t in q['trials']:
                    check(last<t[0]<q['t'],'End-to-end clock')
                    last=t[0]
                last=q['t']
                entries.append(q)
        check(math.isclose(sum(runs[k][m][-1]['t']for k in keys),g['seconds']),'Total time')
        complete=[q for q in entries if q['t']<=60]
        for key,a in [('full',entries),('completed',complete)]:
            for name,v in g[key].items():
                if name=='peak':s=max((q['big']for q in a),default=0)
                elif name=='sites':s=len(a)
                elif name=='sites_with_support':s=sum(q['same']>0 for q in a)
                else:s=total(a,name)
                check(s==v,'Count of '+name)
        for key,group in [('complete',entries),('synchronized',complete),('traces60',entries)]:
            values=[t for r in group for t in r['trials']if key!='traces60'or t[0]<=60.]
            for j,label in enumerate(d['columns']):
                check(sum(t[j+1]for t in values)==g[key][label],'Initial geometry')
        s=g['completed']
        report[m]=dict(seconds=round(g['seconds'],2),**g['synchronized'],**{k:s[k]for k in ('sites','same','both','far','large','tried','negative_same')})
def reconcile(rows,reference,source):
    if isinstance(reference,dict):
        check(all(r.keys()==reference.keys()for r in rows),source+' fields')
        for key,x in reference.items():reconcile([r[key]for r in rows],x,source+' '+key)
    else:check(math.isclose(sum(rows),reference,abs_tol=1.e-7),source+' total')
def audit_area(d,clock,out):
    table=out['area_mm2']={}
    check(set(d)=={'main','other'},'Missing triangulation check')
    for method,r in d.items():
        keys=r['rolls']
        check(keys==clock['order']and keys[-2:]==['PHerc0846A','PHerc0846B'],'Area clusters')
        check(r['alternate']==(method=='other'),'Area split')
        view=table[method]={}
        for mode,summary in r['groups'].items():
            scans=[r['scans'][k][mode]for k in keys]
            a=summary['totals']
            reconcile(scans,a,'Unique area')
            for s in [*scans,a]:
                check(0<=s['largest']<=s['available']+1.e-7<=s['nominal']+1.e-6,'Overlapping area')
                for k,t in s['methods'].items():
                    check(-1.e-7<=t['consensus']<=t['aligned']+1.e-7<=t['usable']+2.e-7<=s['available']+3.e-7,'Support area')
                    check(t['largest']<=t['aligned']+1.e-7 and t['common_before']<=t['aligned']+1.e-7 and
                       t['common_after']<=s['methods']['RC14']['aligned']+1.e-7,'Per-method common support')
                    check(math.isclose(t['aligned']+t['gained']-t['lost'],s['methods']['RC14']['aligned'],abs_tol=1.e-7),'Net area')
                    if 'paid'in t:check(t['paid_largest']<=t['paid']+1.e-7<=t['prefix']+2.e-7<=t['aligned']+3.e-7,'Timing coverage')
                for k,t in s['repairs'].items():
                    check(math.isclose(t['aligned']+t['lost']-t['gained'],s['methods'][k]['aligned'],abs_tol=1.e-7),'Edit area')
                    check(t['count']==(63 if s is a else 7)and t['random']<=s['available']+1.e-7,'Fixed review count')
            summary0=view[mode]=dict(available=a['available'],nominal=a['nominal'],methods={})
            for k,x in a['methods'].items():
                delta=a['methods']['RC14']['aligned']-x['aligned']
                alt=summary['paired'][k]['aligned']
                check(math.isclose(delta,alt['delta'],abs_tol=1.e-7),'Area gain')
                vals=[s['methods']['RC14']['aligned']-s['methods'][k]['aligned']for s in scans]
                vals=vals[:7]+[vals[7]+vals[8]]
                check(sum(t>1.e-9 for t in vals)==alt['wins']and sum(t< -1.e-9 for t in vals)==alt['losses'],'Grouped comparisons')
                row=summary0['methods'][k]={q:round(x[q],4)for q in ('aligned','consensus','largest','paid','common_before','common_after')if q in x}
                row['interval_8']=[round(t,4)for t in alt['grouped']]
                if k in a['repairs']:row['edited']=round(a['repairs'][k]['aligned'],4)
                if 'paid'in x:
                    arm='Near'if k=='RC14'and mode=='central'else k
                    check(x['sites']==clock['comparisons']['all'][arm]['completed']['sites'],'Paired time allowance')
def audit_exchange(d,recto,out):
    scans=list(d['scans'].values())
    check(len(scans)==9 and sum(d['plan'].values())==324,'Exchange denominator')
    reconcile(scans,{n:d[n]for n in ('original','paired')},'Two-chart reversal')
    out['exchange']={}
    for mode,s in d['original'].items():
        first=recto['groups']['all']['stats'][mode]if 'groups'in recto else None
        for k,v in s['methods'].items():
            if first and k not in ('Plane','Zero'):
                check(all(first['results'][k][n]==v[n]for n in ('target','other','missing','strict95','hit2')),'Changed reference experiment')
    for g in [*scans,{k:d[k]for k in ('original','paired')}]:
        p=g['paired']
        for side in ('first','second'):
            for m,v in p[side].items():
                pop=v['population']
                check(pop['traces']==p['first']['full']['population']['traces'],'Different subsets')
                check(pop['dual']<=pop['target']<=pop['positions'],'Ray eligibility')
                for arm,result in v['methods'].items():
                    check(result['target']+result['other']+result['missing']<=pop['target']and
                          result['other']+result['dual_target']<=pop['dual'],'Contact count')
        for m,v in p['switched'].items():
            check(v['total']==p['first'][m]['population']['dual'],'First-frame correspondence')
            for k,q in v['methods'].items():
                for tag,e in q.items():
                    check(all(z>=0 for z in e.values())and sum(e.values())==e['covered']*2,'Switch outcomes')
                    check(v['total']>=q['all']['covered']>=q['common']['covered'],'Different support')
                if k not in ('Plane','Zero'):check(q['common']['covered']==v['shared'],'Identical supported rays')
                check(q['all']['both']<=p['first'][m]['methods'][k]['dual_target'],'Incorrect switch')
    for m,s in d['paired']['switched'].items():
        check(d['plan']['Paired']==d['paired']['first'][m]['population']['traces'],'Different eligible lines')
        out['exchange'][m]=dict(total=s['total'],shared=s['shared'],correct={k:[v['all']['both'],v['common']['both']]
               for k,v in s['methods'].items()})
def verify_sum(whole,items,source):
    check(len(items)>0,'No component counts in '+source)
    if isinstance(whole,dict):
        for f,v in whole.items():
            verify_sum(v,[q[f]for q in items],source+'/'+f)
    else:check(math.isclose(sum(items),whole,rel_tol=1.e-8,abs_tol=1.e-9),'Different aggregate '+source)
def audit_transfer(z,out):
    d=z['instance_transfer']
    check(d['model']==z['recto']['config']['replication']['recto-joint.npz']and
          d['previous']==z['wide']['sealed'],'Instance transfer ancestry')
    show=out['instance_transfer']={}
    for group,num,lines in [('original',13,831),('additional',19,1192)]:
        rows=d['items'][group]
        stats=d['results'][group]
        check(len(rows)==num,'Transfer sample')
        verify_sum(stats,rows,group)
        summary=show[group]={}
        for band,arms in stats['counts'].items():
            check(len(set(r['n']for r in arms.values()))==1,'Unequal number of rays')
            target=arms['Recto']
            for m,u in arms.items():
                fields=['target','wrong','unknown','missing']
                check(sum(u[q]for q in fields)==u['n']and u['traces']==lines,'Unexpected label denominator')
                if 'shared'in band:check(u['missing']==0,'Missing output in common band')
                if m=='Recto':continue
                for i,f in enumerate(fields):
                    check(sum(u['switches'][str(i)+str(j)]for j in range(4))==u[f]and
                          sum(u['switches'][str(j)+str(i)]for j in range(4))==target[f],'Transition counts')
                check(u['fixed']==u['switches']['10']and u['lost']==u['switches']['01'],'Wrong-layer switches')
                if band in ('full','outer'):
                    ref=z['wide']['study'][group]['groups'][band][m]
                    check(all(ref[f]==u[f]for f in fields),'Divergent published ground truth')
            if band in ('near','full','near_shared','shared','shared_outer'):
                summary[band]={m:[p['n'],p['target'],p['wrong'],p['missing']]for m,p in arms.items()}
    check(show['original']['near']['Native'][:3]==[569337,541283,1830],'Original v5 counts')
def audit_prior(z,out):
    d=z['prior_charts']
    check(d['exposed']and d['model']==z['recto']['config']['replication']['recto-joint.npz'],'Retrospective use')
    check(len(d['rolls'])==9 and len(z['atlas']['charts'])==9,'Retrospective sample')
    result=out['backcheck']={}
    for band,data in d['stats'].items():
        verify_sum(data['results'],[r['stats'][band]['results']for r in d['rolls']],'Retrospective methods')
        for m,stats in data['results'].items():
            if m=='RC14':continue
            names=['target','other','missing','wrong_traces','strict95']
            old=[q['stats'][band]['results']['RC14'if m=='First'else m]for q in z['atlas']['charts']]
            for key in names:check(stats[key]==total(old,key),'Original results changed')
        result[band]={m:dict(target=p['target'],other=p['other'],strict=p['strict95'],missing=p['missing'])for m,p in data['results'].items()}
def audit_motion(d,out):
    verify_sum(d['pooled'],list(d['by'].values()),'Moving front')
    report=out['motion']={}
    for band in ['all','beyond24','beyond48']:
        info=d['pooled'][band]
        check(len(d['by'])==3 and info['lines']==120 and info['rays']>=info['shared'],'Development sample')
        table=report[band]={}
        for m in ('arc','bent'):
            u=info[m]
            check(u['hit2']<=u['target']and u['target']+u['tail']<=info['rays']and
                  u['both']+u['both8']<=info['shared']and u['missing']<=u['tail'],'Heights')
            table[m]=dict(available=info['rays'],shared=info['shared'],**u)
def audit_growth(z,out,replay=False):
    doc=z['existing_whole' if replay else 'growth']
    check(bool(doc.get('retrospective'))==replay,'Whole-sheet study identity')
    dev=doc['development']
    verify_sum(dev['pooled'],list(dev['by'].values()),'Development surface')
    check(dev['pooled']['metrics']['all']['total']['sites']==20,'Expected 20 preliminary sites')
    methods=dev['pooled']['metrics']['all']['methods']
    check(dev['advance']==all(methods['Bent'][j]>methods['Arc'][j]for j in ('good','largest')),'Condition for new CT')
    printed=out['reused_sheets' if replay else 'grown']={}
    printed['development']={m:[u['good'],u['largest'],u['extreme']]for m,u in methods.items()}
    for tag in ('dev_edits','profile_edits','score_edits'):
        if tag not in doc:continue
        edits=doc[tag]
        if tag=='score_edits':check(doc['profile_edits']['gate'],'Unvalidated edits')
        verify_sum(edits['pooled'],list(edits['by'].values()),tag)
        table=printed[tag]={}
        net=severe=0.
        for name,value in edits['pooled'].items():
            stages=value['measure']['all']['methods']
            acc=value['account']
            u=stages['before'];v=stages['after']
            check(acc['bad']==0 and math.isclose(acc['added']-acc['lost'],v['good']-u['good'],abs_tol=1.e-8),
                  'Edit discrepancy')
            if name=='Unchanged':
                check(math.isclose(edits['control'],acc['lost']/max(u['good'],1.e-9),abs_tol=1.e-8),'Protected area loss')
            else:
                net+=v['good']-u['good']
                severe+=v['extreme']-u['extreme']
            table[name]=dict(edited=acc['edited'],changes=acc['changes'],loss=acc['lost'],gain=acc['added'],
                      fixed=acc['fixed'],new=acc['switched'],bad=acc['bad'],unprotected=acc['new_unsafe'])
        check(abs(net-edits['net'])<1.e-8 and abs(severe-edits['severe'])<1.e-8,'Edit area changed')
        all_better=all(sum(v['account']['added']-v['account']['lost'] for k,v in part.items() if k!='Unchanged')>0
                       for part in edits['by'].values())
        allowed=net>0 and severe<=1.e-10 and table['Slope']['gain']>table['Slope']['loss'] and edits['control']<=.005
        check(edits['gate']==(allowed and (tag=='dev_edits' or all_better)),'Project eligibility')
        table['check']=dict(gain=net,extreme_change=severe,loss_fraction=edits['control'],passed=edits['gate'])
    if 'score'not in doc:return
    check((replay or dev['advance'])and doc['protocol']['budget']==60 and doc['protocol']['width']==192,'Large-study eligibility')
    for which in ('score','score_other'):
        if which not in doc:continue
        study=doc[which]
        verify_sum(study['pooled'],list(study['by'].values()),which)
        for k,r in study['by'].items():
            for name,cases in doc['clocks'][k].items():
                check(len(cases)==r['work'][name]['sites']and (len(cases)==6 if replay else len(cases)<=3) and
                    sum(v['traced']for v in cases)==r['work'][name]['meshes'],'Sheet outputs')
                for stage,cap in [('read',60),('trace',60),('read55',55),('read65',65)]:
                    passing=sum(v['traced']and v['surface']<=cap if stage=='trace'else v['complete']and v['time']<=cap for v in cases)
                    check(passing==r['clocks'][stage][name]['sites'],'Finished within budget')
        for band,stats in study['pooled']['metrics'].items():
            report=printed[which+'_'+band]={}
            total_area=stats['total']
            def le(a,b):return a<=b+1.e-8
            for m,u in stats['methods'].items():
                check(le(u['largest'],u['good'])and le(u['good'],u['aligned'])and le(u['aligned'],u['seen'])
                    and le(u['seen'],u['present'])and le(u['present'],total_area['area']),'Physical coverage')
                check(le(u['both'],u['contact'])and le(u['contact'],total_area['dual'])and
                     le(u['shared_good'],total_area['shared'])and le(u['safe_good'],u['good']),'Contact accounting')
                report[m]=dict(area=total_area['area'],dual=total_area['dual'],**{n:u[n]for n in
                    ('seen','good','largest','extreme','contact','shared_good','shared_contact','safe_good')})
                if band=='all':
                    for stage in ('read','trace','read55','read65'):
                        d=study['pooled']['clocks'][stage][m]
                        check(le(d['good'],u['good'])and le(d['contact'],u['contact']),'Cutoff exceeds full study')
                        report[m][stage]=[d['sites'],d['good'],d['contact']]
                if m=='Bent':continue
                common=stats['pairs'][m+'|Bent']
                paired=study['contrasts'][band][m]
                check(math.isclose(paired['common_good']['diff'],common['Bent']['good']-common[m]['good'],abs_tol=1.e-8)
                    and math.isclose(paired['common_contact']['diff'],common['Bent']['contact']-common[m]['contact'],abs_tol=1.e-8),'Shared results')
                report[m]['versus_Bent']=dict(covered=common['common'],dual=common['dual'],
                      gain=paired['common_good']['diff'],risk=paired['common_contact']['diff'])
def audit_common(d,out):
    rolls=d['ordered'];entries=d['per_scan'];methods=d['methods']
    check(len(rolls)==9 and set(entries)==set(rolls)==set(d['replay']) and
         set(methods)==set('RC11 RC12 RC13 Wide Relay First RC14 Native Near'.split()),'Editing roster')
    verify_sum(d['total'],list(entries.values()),'All paired edits')
    def check_pair(a,b):
        check(0<=b['good']<=b['tracks'] and 0<=b['bad']<=b['tracks']-b['good']and
            b['contacts']<=b['dual']<=b['rays'] and b['target']+b['contacts']<=b['live']<=b['rays'],'Edit domains')
        check(a['live']==b['live'] and a['rays']==b['rays'] and a['dual']==b['dual'],'Same input support')
        check(a['good']+b['fixed']-b['damaged']==b['good']and a['bad']-b['clear']+b['introduced']==b['bad'],'Edit strip accounting')
        check(a['contacts']-b['b_to_a']-b['b_to_unknown']+b['a_to_b']+b['unknown_to_b']==b['contacts'],'Paired contact counts')
        g=b['area']
        check(math.isclose(a['area']['aligned']+g['gained']-g['lost'],g['aligned'],abs_tol=1.e-8)and
            -1.e-8<=g['largest']<=g['aligned']+1.e-8 and g['aligned']<=g['usable']+1.e-8,'Edit cell accounting')
    for k in rolls:
        u=entries[k]
        for m in methods:
            rows=d['replay'][k][m]
            check(len(rows)==36 and rows[-1][0]==d['seconds'][k][m]and rows[0][0]>0 and
                all(a[0]<b[0]for a,b in zip(rows,rows[1:])),'Thirty-six time stamps')
            baseline=u['Profile24'if m in ('Near','Native')else'Profile64']['60']
            check(baseline['tracks']==36 and set(u[m])=={'55','60','65','all'},'Clock sensitivity')
            for key,result in u[m].items():
                t=float('inf')if key=='all'else float(key)
                valid=[p for p in rows if p[0]<=t]
                check(result['processed']==len(valid)and result['saved']==sum(v[1]for v in valid)
                    and result['declined']==sum(1-v[2]for v in valid)and
                    result['xy_intersections']==sum(v[3]for v in valid),'Replay completion')
                check_pair(baseline,result)
    report=out['same_input']={}
    for m,v in d['total'].items():
        row=dict(v['60'])
        row['sensitivity']={t:[r['processed'],r['good'],r['contacts'],r['area']['aligned']]for t,r in v.items()}
        report[m]=row
        if m in methods:
            baseline='Near'if m in ('Near','Native')else 'RC14'
            for f,stats in d['against_recto'][m].items():
                def count(r):return r['area'][f]if f in r['area']else r[f]
                check(math.isclose(stats['delta'],count(d['total'][baseline]['60'])-count(row),abs_tol=1.e-8),'Edit effect')
def audit_selection(d,out):
    groups=d['groups'];methods=d['methods']
    check(len(groups)==3 and len(methods)==10 and sum(g['n']for g in groups.values())==120,
          'New window study')
    check(d['policy']=='4254390a865a20c78778a6623785fbe25234e0091781ba67574d3bb0437522d6','Different policy')
    pool={};by={}
    def check_counts(u):
        P=u['positive'];N=u['negative']
        check(0<=u['tp']<=P and u['budget']==N//100 and 0<=u['worst']<=u['fp']<=u['budget']and
            u['tp']+u['fp']<=u['covered']<=P+N and 0<=u['tp50']<=P and 0<=u['fp50']<=N,'Equal FP ledger')
    valid=[g for g,t in groups.items()if t['scored']and t['positive']and t['scored']>t['positive']]
    for k,doc in groups.items():
        by[k]={}
        check(set(doc['cost'])==set(methods)and doc['measured']<=doc['n'],'Coverage roster')
        if not doc['scored']:continue
        for m in methods:
            result=doc['total'][m]
            u=result['full']
            check(u['positive']==doc['positive']and u['negative']+u['positive']==doc['scored']==u['covered']
                and u['budget']==u['fp'],'Common label support')
            for key in ('full','5','60','interior'):check_counts(result[key])
            check(result['5']['covered']<=result['60']['covered'],'Clock order')
            for label in ('positive','negative','covered'):
                check(sum(row[m][label]for row in doc['local'])==u[label],'Render partition')
            by[k][m]=dict(tp=u['tp'],fp=u['fp'],worst=u['worst'],pos=u['positive'],tp50=u['tp50'],fp50=u['fp50'],
                 ap=u['ap'],seconds=doc['cost'][m]['seconds'],tp60=result['60']['tp'],fp60=result['60']['fp'])
    for m in methods:
        p=[by[k][m]for k in valid]
        if not p:continue
        rate=lambda z:z['tp']/z['pos']
        effects=[rate(by[k][m])-rate(by[k]['four'])for k in valid]
        pool[m]=dict(tp=total(p,'tp'),fp=total(p,'fp'),positive=total(p,'pos'),tp60=total(p,'tp60'),
          fp60=total(p,'fp60'),tp50=total(p,'tp50'),fp50=total(p,'fp50'),worst=max(q['worst']for q in p),
          wins=sum(v>0 for v in effects),worst_change=min(effects),delta=sum(effects)/len(p),
          recall=sum(rate(r)for r in p)/len(p),seconds=total(p,'seconds'))
    win=False
    if pool:
        a,b=pool['order'],pool['four']
        win=len(valid)==3 and a['wins']>=2 and a['delta']>0 and a['tp']>b['tp']and a['worst_change']>=-.05
    out['automatic_selection']=dict(pool=pool,scans=by,eligible=valid,advance=win)
def audit_controls(d,out):
    g=d['guide'];r=d['ink']
    check(g['seal']==r['seals']['trace']and len(g['roll'])==len(r['roll'])==6 and
        set(g['number'])==set(r['number'])and len(g['number'])==5,'Positive control objects')
    for table in (g,r):
        a=table['groups'];u=a['representative']
        check(a['all']['sites']==163 and u['sites']==146 and a['duplicate']['sites']==17,'Box duplication')
        for key in (['sites','traced','stats','eligible']if table is g else['sites','reference','seeds','controls','methods']):
            verify_sum(a['all'][key],[u[key],a['duplicate'][key]],'Duplicate boxes')
            for level in ['number','roll']:
                verify_sum(u[key],[q[key]for q in table[level].values()if key in q],'Object control partition')
    z=out['positive_geometry']={}
    for mode,s in g['groups']['representative']['stats'].items():
        p=s['population']
        check(p['dual']==0 and p['shared']<=p['target']and p['traces']==g['groups']['representative']['traced'],'Letter surface')
        row=z[mode]={'population':p}
        for m,a in s['methods'].items():
            check(a['other']==0 and a['missing']+a['target']<=p['target']and a['hit2']<=a['target']and
                a['shared_target']<=p['shared']and a['strict95']<=p['traces'],'Letter geometry domains')
            row[m]=[a['target'],a['missing'],a['strict95'],a['shared_target'],a['tail']]
    z=out['positive_ink']={}
    for name,b in {**r['roll'],**r['groups']}.items():
        if not b['sites']:continue
        for cls,v in b['reference'].items():
            check(v['strict']<=v['raw']<=v['inside']<=v['on_grid']<=v['window']<=v['all']and
                  v['strict_16']<=v['strict_cases']<=v['has_label']<=b['sites'],'Pilot labels')
            attempts=[]
            for m,u in b['methods'].items():
                x=u['counts'][cls]
                check(x['all']==v['all']and x['attempt']<=v['strict']and
                      x['attempt']==x['kept']+x['lost_geometry']+x['lost_reader']and
                      x['registered']==x['kept']+x['lost_reader']and x['low_rescue']<=x['rescue']and
                      x['kept_16']<=x['kept_cases']<=x['attempt_cases'],'Independent starts')
                attempts.append(x['attempt'])
            check(len(set(attempts))==1,'Pilot sites depend on solver')
        t=b['reference']['ink']
        item=z[name]=dict(n=b['sites'],seeds=b['seeds'],lows=b['controls'],ink={k:t[k]for k in
          ['all','inside','raw','strict','has_label','strict_cases','strict_16']})
        for m,u in b['methods'].items():
            q=u['counts']
            item[m]=dict(blank=q['blank']['kept'],blank_rescue=q['blank']['rescue'],
              **{k:q['ink'][k]for k in ['attempt','kept','kept_cases','kept_16','rescue','lost_geometry','lost_reader']})
def clock_sensitivity(d,out):
    """Keep the common completed charts distinct from work finished by only one method."""
    from itertools import combinations_with_replacement
    from collections import Counter
    import functools
    order=d['order'];c=d['columns'];runs=d['runs'];k0='time_comparison'
    check(len(order)==9 and set(order[-2:])=={'PHerc0846A','PHerc0846B'},'Group fragments')
    @functools.lru_cache(None)
    def weights(n):
        reps=[]
        for batch in combinations_with_replacement(range(n),n):
            frequency=Counter(batch)
            mass=math.factorial(n)//math.prod(math.factorial(v)for v in frequency.values())
            reps.append((list(frequency.items()),mass))
        check(sum(mass for _,mass in reps)==n**n,'Bootstrap weights')
        return reps
    @functools.lru_cache(None)
    def interval(group):
        n=len(group)
        vals=Counter()
        for vector,count in weights(n):vals[sum(group[i]*mult for i,mult in vector)]+=count
        cumulative=0;limits=[]
        for val,mass in sorted(vals.items()):
            cumulative+=mass
            while len(limits)<2 and cumulative*40>=n**n*[1,39][len(limits)]:limits.append(val)
        return [sum(group),*limits]
    def delta(v):
        diff=tuple(v[:7]+[v[7]+v[8]])
        return interval(diff)
    def totals(items):
        ans={k:sum(r['trials'][i][j+1]for r in items for i in range(6))for j,k in enumerate(c)}
        ans.update(sites=len(items),**{key:total(items,key)for key in
            ('same','far','both','starts','tried','recovered','negative_same','large')})
        check(ans['traces']==6*ans['sites'],'Complete traces')
        return ans
    report=out[k0]={}
    for m in d['comparisons']['all']:
        comparison='Near'if m in ('Near','Native')else'RC14'
        block=report[m]={}
        for limit in [55,60,65,math.inf]:
            chosen=[];shared=[];matched=[];deltas={k:[]for k in ('strict95','other','wrong_traces','target','same')}
            for k in order:
                pair=list(zip(runs[k][m],runs[k][comparison],strict=True))
                check(all(x['id']==y['id']for x,y in pair),'Mismatched chart')
                ordinary=[x for x,y in pair if x['t']<=limit]
                chosen.extend(ordinary)
                ok=[(x,y)for x,y in pair if max(x['t'],y['t'])<=limit]
                shared.extend(x for x,y in ok)
                matched.extend(y for x,y in ok)
                base=totals([x for x,y in ok]);new=totals([y for x,y in ok])
                for f in deltas:deltas[f].append(new[f]-base[f])
            entry=block[str(limit)if limit!=math.inf else 'all']=dict(total=totals(chosen),common=totals(shared),
                    comparator=totals(matched))
            if limit==60:
                check(entry['total']['sites']==d['comparisons']['all'][m]['completed']['sites'],'Deadline reconciliation')
                entry['paired_difference']={k:delta(v)for k,v in deltas.items()}
                for key,t in entry['paired_difference'].items():
                    check(t[0]==entry['comparator'][key]-entry['common'][key],'Common chart difference')
def audit_more_turns(d,out):
    results=out['measured_turns']={}
    for name,r in d.items():
        k=r['key'];n=r['n']
        check(r['cohort']==name and (name=='spatial'or n=={'initial':15,'replication':14,'third':12}[name]),'Station registration')
        check(k==d['initial']['key']and k in ('Axis','Bare'),'Preselected follower')
        full=r['groups']['all'];a=full['Axis'];b=full['Bare'];p=full['Presence'];m=full['Mounted']
        risk=lambda q:q[1]+q[2]
        if name=='initial':
            use=a[0]>max(p[0],b[0])and risk(a)<=min(risk(p),risk(b))
            check(k==('Axis'if use else'Bare'),'Descriptor decision')
            f=full[k]
            check((f[0]>m[0]and risk(f)<risk(m)and f[4]<3*n)==r['advance'],'Advance condition')
        for tag,arms in r['groups'].items():
            check(all(len(t)==5 and min(t)>=0 for t in arms.values())and
                  len(set(sum(t)for t in arms.values()))==1,'Turn measurement totals')
            if tag in ('all','deadline'):check(sum(arms[k])==30*n,'Ten checks per guide')
            if tag=='far':check(sum(arms[k])==18*n,'Six far checks')
            if tag=='middle':check(sum(arms[k])==10*n,'Middle checks')
        for arm,values in r['pairs'].items():
            for condition,v in values.items():
                matrix=v['transitions']
                s,t=v['baseline'],v['candidate']
                check([sum(row)for row in matrix]==s and [sum(q)for q in zip(*matrix)]==t,'Turn transitions')
                if condition=='all':check(s==full[arm]and t==full[k],'Contact totals')
                else:check(s[-1]==t[-1]==0,'Coverage filter')
                for key,gain in [('target',t[0]-s[0]),('competitor',risk(t)-risk(s))]:
                    q=v[key]
                    check(q['difference']==sum(q['by_station'])==gain and len(q['by_station'])==n,'Cluster difference')
        if name=='spatial':
            check(d['initial']['advance']and not any(q['historical']for q in r['times'].values()),'New station provenance')
        results[name]=dict(n=n,selection=k,full=full,far=r['groups']['far'],common=r['groups']['common'],
                  vs_v5={m:r['pairs']['Mounted']['paired'][m]for m in ['candidate','baseline']})
def audit_exposure(d,z,out):
    summary=d['summary'];info=d['info'];checks=d['blocks']
    check(info['early']['boxes']==2 and info['early']['groups']<=info['guard']['groups']<=info['number']['groups'],'Exclusion sets')
    check(checks['extended_signs']and checks['additional']['adjacent_or_same']==0 and
          all(checks['revisit_'+group]['adjacent_or_same']==0 for group in ['fit','development']),'CT exposure')
    for tag in ['early','guard','number']:
        for name in ['ink_scores','guide_scores']:
            check(summary[name][tag]['sites']==146-info[tag]['groups'],'Exclusion denominator')
    for name,key,fields in [('ink_scores','ink',['sites','reference','methods','seeds','controls']),
                          ('guide_scores','guide',['eligible','sites','stats','traced'])]:
        one=summary[name]['number'];two=summary[name]['excluded']
        for f in fields:verify_sum(z[key]['groups']['representative'][f],[one[f],two[f]],'Object sensitivity')
    r=out['positive_sensitivity']={}
    for tag in info:
        x=summary['ink_scores'][tag];g=summary['guide_scores'][tag]['stats']['full']
        r[tag]=dict(locations=x['sites'],ink=x['reference']['ink']['all'],strict=x['reference']['ink']['strict'],
             kept={m:s['counts']['ink']['kept']for m,s in x['methods'].items()},population=g['population']['target'],
             hits={m:s['target']for m,s in g['methods'].items()})
def audit_sign_geometries(doc,z,out):
    g=doc['data'];u=g['groups']['representative'];merged=g['number']
    check(doc['fit_or_development']==['PHerc0306','PHerc0358']and len(merged)==5 and len(g['roll'])==6,'Letter control provenance')
    check(g['total']==163 and u['sites']==146 and u['eligible']==144 and u['traced']==864 and
       sum(u['status'].values())==146 and g['groups']['duplicate']['sites']==17,'Registration coverage')
    if 'control_signs'in z:check(z['control_signs']['guide']==g,'Inconsistent guide partition')
    for f in ['eligible','sites','stats','traced']:
        verify_sum(g['groups']['all'][f],[u[f],g['groups']['duplicate'][f]],'All published controls')
        for level in [g['roll'],merged]:verify_sum(u[f],[q[f] for q in level.values()],'Same object')
    summary=out['known_positions']={}
    for label,items in [('all',list(merged.values())),('unseen_objects',[t for k,t in merged.items()if k not in doc['fit_or_development']])]:
        d=summary[label]={k:sum(row[k]for row in items)for k in ('sites','eligible','traced')}
        for band in ['central','full','outer']:
            rows=[v['stats'][band] for v in items]
            n=sum(t['population']['target']for t in rows)
            arm=d[band]=dict(n=n)
            for k in rows[0]['methods']:
                sub=[q['methods'][k]for q in rows]
                for q,t in zip(sub,rows):
                    v=t['population']
                    check(q['missing']+q['target']<=v['target']==v['shared'] and
                         q['shared_target']==q['target']and q['hit2']<=q['target']and v['dual']==0 and q['other']==0,
                         'Published locations have a single surface')
                arm[k]=[sum(t[f] for t in sub)for f in ['target','hit2','tail','strict95']]
def audit_priority(z,out):
    report=out['first_guide']={}
    q=z['first_guide']
    check(q['orders']==720 and set(q['studies'])=={'main','other'},'Six-guide order sweep')
    close=lambda a,b:math.isclose(a,b,abs_tol=1.e-7)
    for label,rows in q['studies'].items():
        t=z['area'][label]
        check(q['clock']==t['clock']and rows['areas']==z['sources']['next26/area_'+label+'/timed'],'Changed timing or areas')
        view=report[label]={}
        for band,controls in rows['bands'].items():
            tot=t['groups'][band]['totals']
            base=tot['methods']
            detail=view[band]={}
            for k,times in controls.items():
                detail[k]={}
                for key,v in times.items():
                    a=v['base'];b=v['recto'];d=v['delta'];shared=v['on_both']
                    for s in [a,b,d,*shared.values()]:
                        check(all(s['worst']-1.e-7<=s[n]<=s['best']+1.e-7 for n in ('first','mean')),'Invalid order range')
                    check(a['best']<=v['upper']+1.e-7 and b['worst']>=v['lower']-1.e-7 and
                       v['lower']-v['upper']-1.e-7<=v['site_min']<=d['worst']+1.e-7,'One-to-one order bound')
                    for n in ('first','mean'):
                        check(close(b[n]-a[n],d[n])and close(shared['recto'][n]-shared['base'][n],shared['delta'][n])
                           and max(shared['recto'][n],shared['base'][n])<=shared['shared'][n]+1.e-7,'One-to-one order difference')
                    if key=='full':
                        check(v['sites']==[54,54]and close(v['upper'],base[k]['aligned'])and
                             close(v['lower'],base['RC14']['consensus']),'Full single-source counts')
                    elif key=='timed':
                        check(v['sites']==[base[o]['sites']for o in (k,'RC14')]and close(v['upper'],base[k]['paid']),'Timed order sample')
                    else:check(key=='both'and v['sites'][0]==v['sites'][1],'Jointly completed')
                    check(close(sum(v['first_by_scan'].values()),d['first'])and close(v['interval']['delta'],d['first'])
                      and set(v['first_by_scan'])==set(t['rolls'])and 0<=v['wins']<=720,'Orders and groups')
                    if k!='RC14':
                        detail[k][key]=[round(u,4)for u in (a['first'],b['first'],d['worst'],v['site_min'],
                            shared['delta']['worst'],*v['interval']['grouped'])]
def audit_refocus(z,out):
    study=z['refocus']
    rec=study['reference']
    check(rec['roll']=='PHerc0800'and(rec['positive'],rec['main'],rec['mapped'])==(953,855,62643),'Fixed off-center selection')
    check(rec['unique']<=rec['positive'] and rec['gap']['n']==rec['competing']<=rec['positive'],'Raw CT support')
    src=next(v for v in z['overview']['arc']['studies'] if v['tag']==rec['roll'])
    check(src['support']==rec['mapped'],'Mapping changed')
    ref=study['summary']
    expect={'original'}|{k+str(j)for k in ('arc','recto')for j in range(4)}
    check(set(ref['views'])==expect and set(ref['tests'])=={'original','arc','recto','all'},'Restart completeness')
    for v in ref['views'].values():
        check(0<len(v['centers'])==len(v['controls'])==v['frames']<=5 and v['distinct']<=rec['positive'],'Framing sequence')
        check(all(0<=c<=raw<=rec['positive']for c,raw in zip(v['controls'],v['centers'])),'Invalid response')
    summary=out['framing']={}
    for name,d in ref['tests'].items():
        for tag,t in d.items():
            check(0<=t['main']<=min(t['pixels'],rec['main'])and 0<=t['largest']<=t['pixels']<=rec['positive'],'Component sizes')
            check(ref['tests']['all'][tag]['pixels']<=t['pixels'],'All-views conjunction')
            if tag.startswith('shift_'):check(t['pixels']<=d[tag[6:]]['pixels'],'Framing support')
        for prefix in ('','shift_'):
            get=lambda key:d[prefix+key]['pixels']
            check(get('controls')<=get('depth')<=get('ordered')<=get('support')and
                  get('ordered')+get('reversed')<=get('support'),'Depth control consistency')
        summary[name]=[d[v]['pixels']for v in 'support ordered depth controls shift_support shift_controls reversed'.split()]
def audit_overview(z,out):
    scopes=out['aligned_context']={}
    source=None
    for name,doc in z['overview'].items():
        rows=doc['studies']
        check(len(rows)==2 and {r['tag']for r in rows}=={'PHerc0800','PHerc0846B'},'Expanded locations')
        targets=sorted((q['name'],q['order'],q['tag'])for q in rows)
        if source is None:source=targets
        check(source==targets,'Different expansion controls')
        dest=scopes[name]={}
        for r in rows:
            check(r['order']in (0,1)and len(r['restarts'])==4,'Restart schedules')
            if r.get('incomplete'):
                check(r['support']==0 and any('rejected'in q for q in r['restarts']),'Invalid missing trial')
                dest[r['tag']]=dict(available=0,incomplete=True)
                continue
            check(r['shape']==[768,768]and 0<=r['center']<=min(289,r['support']),'Center sharing')
            for q in r['restarts']:
                n=[q[k]for k in 'chart near normal tangent reciprocal clean registered'.split()]
                check(n==sorted(n,reverse=True)and n[-1]>=r['support'],'Invalid common map')
            brief=dest[r['tag']]=dict(support=r['support'],box=r['center'])
            for label in ('same','opposite','target_same','target_opposite'):
                d=r[label]
                limit=r['center'if label.startswith('target_')else'support']
                for k,data in d.items():
                    size=data['pixels']
                    check(0<=data['components']<=size<=limit and 0<=data['largest']<=size,'Component bounds')
                    if label.startswith('target_'):
                        check(size<=r[label[7:]][k]['pixels'],'Target outside common map')
                counts={k:v['pixels']for k,v in d.items()}
                check(counts['all_four']<=min(counts.values()),'Four-way intersection')
                check(3*counts['three_plus']+counts['all_four']<=sum(counts[k]for k in ('V3','V4','Argus','Ink864')),'Votes')
                brief[label]=[counts['three_plus'],counts['all_four'],d['all_four']['largest']]
def audit_resident(z,out):
    rec=z['resident'];dev=rec['development']
    v=dev['total'];check(len(dev['cases'])==20,'Engineering cohort')
    eligible=[]
    for m,totals in v.items():
        check(totals['n']==20 and totals['seconds']>0,'Missing clocks')
        for k in ('n','good','largest','extreme','sites','same','warnings','seconds','paired','over4','anchors'):
            check(math.isclose(totals[k],sum(d[m][k]for d in dev['by'].values()),abs_tol=1.e-8),'Engineering sum '+k)
        if m=='original':continue
        decision=dev['verdict'][m]
        a=v['original']
        expected=dict(faster=decision['median']>0 and totals['seconds']<=.85*a['seconds'],
            total=all(totals[k]>=.995*a[k]for k in ('good','largest')),
            per_scan=min(d[m]['good']-d['original']['good']for d in dev['by'].values())>=-.05,
            large_error=totals['extreme']<=a['extreme']+.01,
            complete=totals['sites']==a['sites']and totals['anchors']==totals['sites'],
            precision=m!='single'or totals['same']==20)
        check(all(decision['checks'][k]==q for k,q in expected.items()),'Development decision')
        if all(decision['checks'].values()):eligible.append(m)
    chosen=min(eligible,key=lambda m:v[m]['seconds'])if eligible else'original'
    check(chosen==dev['selection'],'Changed development decision')
    brief=out['resident']={'choice':chosen,'development':{m:[t['seconds'],t['same'],t['good'],t['extreme']]for m,t in v.items()}}
    if 'test'not in rec:return
    r=rec['test'];s=r['total']
    check(r['mode']==rec['protocol']['selection']==chosen!='original','Selection on test results')
    check(len(r['sites'])==54 and len(r['by'])==9 and len(r['groups'])==8,'Timer counts')
    verify_sum(s,list(r['by'].values()),'Alternate runtime')
    check(set(r['by'])==set(r['controls']),'Missing witness')
    paired=sum(t['new']<t['witness']for t in r['controls'].values())
    t=s['total']['metrics']['all']['methods']
    a,b=t['Bent'],t['resident']
    rules=dict(total=all(b[k]>=.99*a[k]for k in ('good','largest')),
            safety=all(b[k]<=a[k]+.05 for k in ('extreme','contact')),
            objects=sum(p['new']<.98*p['old']for p in r['groups'].values())<=1,
            speed=s['elapsed']<s['source']and paired>=5,solved=s['total']['timing']['resident']['read']==54)
    if chosen=='single':rules['parity']=all(s['parity'][k]==54 for k in ('identical','fields','ct'))
    check(rules==r['conditions']and all(rules.values())==r['promote'],'Runtime acceptance')
    brief.update(promote=r['promote'],unchanged=s['parity'],paired=paired,seconds=[s['source'],s['elapsed']],
        fixed={k:[v['60']['n'],v['60']['good']]for k,v in s['total']['timing'].items()})
def audit(z):
    out={}
    g=z['grid'];b=g['primary']['v5'];a=g['primary']['RC14']
    for name,t in g['primary'].items():
        for k in ('n','charts','right','other','blank','unknown','gain','loss','corrected','hidden','new_contact'):
            check(t[k]==sum(u[name][k]for u in g['by_block']),'Grid sum '+name+' '+k)
        check(t['n']==b['n']==t['right']+t['other']+t['unknown']+t['blank']and t['blank']==0,'Unmatched coverage')
        check(t['right']-b['right']==t['gain']-t['loss'],'Hit transitions')
        check(b['other']-t['other']==t['corrected']+t['hidden']-t['new_contact'],'Wrong-layer transitions')
    mx=g['transitions']
    for i,key in enumerate(('unknown','other','right')):
        check(sum(mx[i])==b[key]and sum(t[i]for t in mx)==a[key],'Transition table')
    out['equal_coverage']=dict(rays=a['n'],blocks=len(g['by_block']),right=a['right'],v5_right=b['right'],delta=a['right']-b['right'],other=a['other'],
                         v5_other=b['other'],avoided=b['other']-a['other'],directly_corrected=mx[1][2],now_unknown=mx[1][0],new_wrong=mx[0][1]+mx[2][1])
    p=z['reach']['primary'];rows=z['reach']['blocked']
    check(len(rows)==p['groups']and p['points']==12*len(rows),'Unseen control count')
    for k in ('frontRC14','frontV5','fiber'):
        check(all(t[k]['hit']+t[k]['far']+t[k]['missing']<=12 for t in rows),'Unseen controls')
        check(sum(t[k]['hit']for t in rows)==p[k]['hits'],'Unseen control sum')
    out['hidden_marks']=dict(n=p['points'],rc14=p['frontRC14']['hits'],v5_two_stage=p['frontV5']['hits'],v5_wide=z['reach']['original']['native']['hit'])
    out['measured_starts']={}
    for location,t in z['tracks'].items():
        candidates=t['observed']
        keys=['ScrollJoin','RC14']
        for k in keys:
            u=candidates[k]
            check(u['valid']==u['short']+u['long'] and u['used']==u['kept_raw']+u['hit_short'],'Observed-start denominator')
            for f in ('requested','valid','used','hit_short','kept_raw','rank_hit'):
                check(u[f]==sum(r[k][f]for r in t['blocks']),'Track totals')
        s,r=[candidates[k]for k in keys]
        check(s['valid']==r['valid'] and r['used']-s['used']==t['interval']['sum'],'Matched starts')
        out['measured_starts'][location]=dict(requested=r['requested'],eligible=r['valid'],previous=s['used'],rc14=r['used'],change=r['used']-s['used'])
    q=z['repair']['surface']['fresh']
    out['fresh_strict_60s']={}
    for k,a in q.items():
        r=a['60'];check(r['items']==14 and r['stringent']<=r['dense_ok']<=r['full']<=14,'Repair count '+k)
        out['fresh_strict_60s'][k]=r['stringent']
    pair=z['duet']['roll'];out['both_faces_60s']={}
    for k in pair['0841']:
        s=[p[k]['60']for p in pair.values()]
        for r in s:
            check(r['strict']<=r['paired']<=r['total']and r['ink']['fp']<=r['ink']['fp_limit']+.00001,'Duet bounds '+k)
        out['both_faces_60s'][k]=dict(complete=total(s,'strict'),trials=total(s,'total'),other_mesh=total(s,'swaps'),registered_tp=sum(t['ink']['registered']for t in s),fp=sum(t['ink']['fp']for t in s))
    for k in ['RC14','RC14-four','Infill-four']:
        check(out['both_faces_60s'][k]==out['both_faces_60s']['repeat-'+k],'Independent replay diverged '+k)
    out['first_pass']={}
    survey=z['survey']['by_roll']
    for k in survey['PHerc0813']:
        q=[s[k]['prefix']for s in survey.values()]
        check(all(v['seconds']<=60.00001 and v['same']<=v['tried'] for v in q),'Deadline or mask')
        out['first_pass'][k]=dict(windows=total(q,'n'),supported_candidates=total(q,'same'),pherc0813=q[0]['same']if list(survey)[0]=='PHerc0813'else survey['PHerc0813'][k]['prefix']['same'])
    groups=[r for r in z['ink']['screen']if r['tag']!='all'];out['threshold_screen']={}
    for t in sorted(set(r['level']for r in groups)):
        full,short=([r for r in groups if r['level']==t and r['full']==value]for value in (True,False))
        check(total(full,'tiles')==total(short,'tiles')==150 and total(full,'points')==total(short,'points')and not total(short,'different')and not total(short,'delta'),'Threshold replay')
        for rows in (full,short):
            grand=next(r for r in z['ink']['screen']if r['tag']=='all'and r['level']==t and r['full']==rows[0]['full'])
            check(all(total(rows,k)==grand[k]for k in ('points','calls','tiles','different')),'Grand totals')
        out['threshold_screen'][str(t)]=dict(points=total(full,'points'),full=total(full,'calls'),screen=total(short,'calls'))
    s=z['ink']['compact']
    out['ordered']={k:dict(tiles=sum(d[k]['tiles']for d in s.values()),seconds=round(sum(d[k]['seconds']for d in s.values()),3))for k in ('cpu15','equal15','equal60')}
    check(all(r['tiles']==825 for r in out['ordered'].values()),'Ordered tile count')
    audit_links(z,out)
    audit_dispatch(z,out)
    audit_turn(z,out)
    audit_replication(z,out)
    audit_photos(z,out)
    audit_native(z,out)
    audit_field(z,out)
    for k,f in [('third',audit_third),('reused',audit_reused),('sheet7',audit_seven),('shell',audit_shell),('order_panel',audit_orders)]:
        if k in z:f(z,out)
    if 'crossings'in z:audit_crossings(z,out)
    if 'wide'in z:audit_wide(z,out)
    if 'queue'in z:audit_queue(z,out)
    audit_flat(z,out)
    if 'clock'in z:audit_fast(z,out)
    if 'atlas'in z:audit_atlas(z['atlas'],out,'atlas')
    if 'axes'in z:audit_atlas(z['axes'],out,'axis_supplement')
    if 'direct'in z:
        doc=z['direct']
        check(doc['config']['primary']==z['atlas']['source']and doc['config']['mixed']==z['axes']['source'],'Source mismatch')
        check(len(doc['matching']['first'])==12 and len(doc['matching']['records'])==2,'Matched training')
        audit_atlas(doc,out,'ct_training')
        for i,item in enumerate(doc['charts']):
            for band,tot in item['stats'].items():
                for key,row in tot['results'].items():
                    if key=='RC14':continue
                    original=z['axes'if key=='ct'else'atlas']['charts'][i]['stats'][band]['results']['RC14'if key=='reference'else key]
                    check(all(row[s]==original[s]for s in ('target','other','strict95','missing','ontime','intact','hit2','dual_target')),'Changed reference result')
    if 'direct_clock'in z:
        cc=z['direct_clock']
        check(cc['original']==z['clock']['seal']and cc['source']['primary']==z['clock']['version'],'Timing ancestry')
        check(cc['source']['weights']==dict(direct=z['direct']['config']['model'],mixed=z['axes']['config']['model']),'Timing model')
        t={}
        audit_wide({'wide':dict(study=cc['study'],dev={})},t,'direct')
        out['five_timing']=t['wide_rays']
        for name,region in cc['study'].items():
            old=z['clock']['study'][name]
            for m,elapsed in old['seconds'].items():
                check(elapsed==region['seconds'][m],'Re-timed baseline')
                for k in ('outer','full'):
                    check(all(old['groups'][k][m][f]==region['groups'][k][m][f]for f in ['target','wrong','unknown','missing','ontime','target60','wrong60']),'Reused predictions')
    if 'proposals'in z:audit_revisions(z,out)
    if 'first_read'in z:audit_active(z['first_read'],out)
    if 'recto'in z:audit_recto(z['recto'],out)
    if 'short'in z:
        sub={}
        audit_active(z['short'],sub)
        out['second_read']=sub['atlas_read']
    if 'joint'in z:
        audit_joint(z['joint'],out)
        clock_sensitivity(z['joint'],out)
    if 'area'in z:audit_area(z['area'],z['joint'],out)
    if 'sign_geometry'in z:audit_sign_geometries(z['sign_geometry'],z,out)
    if 'box_repeats'in z:
        b=z['box_repeats']
        groups=b['groups']
        check((b['additional'],b['not_acquired'])==(186,1861),'Registered extra coverage')
        check(groups['unique']['boxes']==146 and groups['inclusive']['boxes']==163 and groups['number']['boxes']==114,'Location groups')
        for tag,t in groups.items():
            check(0<=t['targeted']<=t['measured']<=t['boxes']and t['strict']<=t['measured'],'Inputs')
            for kind in ('all','mutual'):
                for m,a in t[kind].items():
                    n=t['scheduled']if kind=='all'else t['both_available']
                    ready=t['both_available']if kind=='mutual'else t['near'if m in ('Near','Native')else'wide']
                    check(a['pairs']==n==a['no_guide']+a['missing']+ready and ready==a['done']+a['render']+a['geometry'],'Unrecorded dropout')
                    check(a['same_boxes']<=a['registered_boxes']<=a['covered_boxes']<=t['targeted'],'Registration locations')
                    check(a['same']<=a['registered']<=min(a['attempt'],a['covered'])and
                        a['rescued']+a['same']<=a['covered']<=a['sites'],'Repeat accounting')
        out['box_check']={g:[t['boxes'],t['wide'],t['near'],t['both_available'],{k:d['same_boxes']for k,d in t['all'].items()}]for g,t in groups.items()}
    if 'additional_focus'in z:
        w=z['additional_focus']
        pos={k:v['complete']['allchecks'] for k,v in z['focus_recto']['cases'].items() if v['complete']['allchecks']}
        check(set(pos)==set(w['result']),'Positive scene follow-up')
        for k,v in w['result'].items():
            check(0<=v['pass2']<=v['pass4']==pos[k]and len(v['by'])==5,'Incomplete distance rule')
            for t in v['by']:
                check(0<t['unique']<=pos[k] and t['pixels']<=t['total']<=t['support'] and
                      t['distance']==sorted(t['distance']) and 0<=t['distance'][0]<=t['distance'][-1]<=4.,'Center sampling')
        for k,d in w.get('wide',{}).items():
            check(k in pos and d['planned']>=d['present']>0,'Window availability')
            ctx=d['measurements']['result']
            check(0<=ctx['allchecks']<=ctx['earlier']==pos[k],'Long-view repeat')
        out['referral']={k:[v['pass4'],v['pass2'],[t['unique']for t in v['by']]]for k,v in w['result'].items()}
    if 'mapped_pairs'in z:
        for k,v in z['mapped_pairs'].items():
            for solver in ['arc','recto']:
                case=next(q for q in z['overview'][solver]['studies'] if q['name']==k)
                check(case['order']==int(v['opposite']) and v['visible']<=case['support']and
                      v['intersection']<=v[solver]<=case['same']['all_four']['pixels'],'Joint area')
            check(0<=v['neither']==v['visible']-v['arc']-v['recto']+v['intersection'],'Reader intersection')
        out['paired_background']=z['mapped_pairs']
    if 'refocus'in z:audit_refocus(z,out)
    if 'overview'in z:audit_overview(z,out)
    if 'timing_check'in z:
        jobs=z['timing_check']['jobs']
        check(len(jobs)==len({(q['site'],q['method'])for q in jobs})==56,'Runtime check')
        station=out['timing_check']={}
        for method in ['Arc','Mounted','Slope','Bent']:
            rows=[p for p in jobs if p['method']==method]
            check(len(rows)==14 and all(min(q['old'],q['new'])>0 and len(q['equal'])>=2 for q in rows),'Repetitions')
            first=[r for r in rows if r['first']]
            probe=[r for r in rows if r['roll']=='PHerc1545']
            check(len(first)==len(set(r['roll']for r in first))==9 and len(probe)==6,'Schedule')
            def paired(t):return [sum(q[p]for q in t)for p in ('old','new')]
            station[method]=dict(first=paired(first),PHerc1545=paired(probe),same=sum(all(t['equal'].values())for t in rows))
    if 'large'in z:audit_large(z['large'],out)
    if 'resident'in z:audit_resident(z,out)
    if 'first_guide'in z:audit_priority(z,out)
    if 'exchange'in z:audit_exchange(z['exchange'],z['recto'],out)
    if 'motion'in z:audit_motion(z['motion'],out)
    if 'prior_charts'in z:audit_prior(z,out)
    if 'instance_transfer'in z:audit_transfer(z,out)
    if 'growth'in z:audit_growth(z,out)
    if 'existing_whole'in z:audit_growth(z,out,True)
    if 'same_input'in z:audit_common(z['same_input'],out)
    if 'selector'in z:audit_selection(z['selector'],out)
    if 'control_signs'in z:audit_controls(z['control_signs'],out)
    if 'sign_exposure'in z:audit_exposure(z['sign_exposure'],z['control_signs'],out)
    if 'measured_turns'in z:audit_more_turns(z['measured_turns'],out)
    if 'panels6'in z:audit_panels(z['panels6'],out)
    if 'reader2'in z:audit_readers(z['reader2'],out)
    if 'remote'in z:audit_remote(z['remote'],z['first_read'],out)
    if 'focus'in z:
        tab={}
        audit_remote(z['focus'],z['joint'],tab,z['short'])
        out['next_distant']=tab['distant_starts']
        if 'distant_wide'in tab:out['next_wide']=tab['distant_wide']
    if 'focus_recto'in z:
        tab={}
        a=z['focus'];b=z['focus_recto']
        reg=b['registration']
        check(reg['targets']==len(a['cases'])==18 and reg['before']==a['plan']['seal'] and
              reg['after']==b['plan']['seal'] and reg['guides']<=4*reg['targets'],'Different starting traces')
        check(a['plan']['models']==b['plan']['models'] and {n:t['tag']for n,t in a['cases'].items()}==
              {n:t['tag']for n,t in b['cases'].items()},'Different readers or origins')
        audit_remote(b,z['joint'],tab,z['short'])
        out['recto_distant']=tab['distant_starts']
        if 'distant_wide'in tab:
            check(set(out['next_wide'])==set(tab['distant_wide']),'Reselected large regions')
            out['recto_wide']=tab['distant_wide']
    return out
def audit_large(study,out):
    sites=study['sites']
    first=set(study['smoke'])
    check(first=={'PHerc0306B','PHerc0358'}and set(sites)-first=={'PHerc0211','PHerc0343','PHerc0846A','PHerc0846B'},'Different scale tests')
    eq=lambda x,y:abs(x-y)<=1.e-8
    names=['Slope','Bent']
    for k,t in sites.items():
        check(0<t['supported']<=t['chart_pixels']<=513**2 and 0<t['tiles']<=t['ct_blocks'],'Sheet availability')
        for m in names:
            work=t['seconds'][m]
            check(0<=work['read']+work['solve']<=work['seconds'] and work['access']['blocks']==t['ct_blocks'],'CT clock')
            check('failure'in work or work['anchor_error']<.021,'Guide registration drift')
        for version in ('primary','alternate'):
            s=t[version]
            for scope,info in s.items():
                both=info['total']['shared'];area=info['total']['area']
                check(0<=both<=area<=s['all']['total']['area']+1.e-8 and info['total']['dual']==0,'Comparative area')
                pair=next(iter(info['pairs'].values()))
                check(eq(pair['common'],both),'Coverage for two solvers')
                for k0,v in info['methods'].items():
                    check(0<=v['largest']<=v['good']+1.e-8 and 0<=v['largest_safe']<=v['safe_good']+1.e-8,'Component area')
                    check(0<=v['exact2']<=v['good']<=v['seen']<=area+1.e-8 and 0<=v['safe_good']<=v['good'],'Support')
                    check(v['good']+v['extreme']<=area+1.e-8 and v['shared_good']+v['shared_extreme']<=both+1.e-8,'Double count')
                    check(v['contact']==0 and eq(pair[k0]['good'],v['shared_good']) and eq(pair[k0]['extreme'],v['shared_extreme']),'Common area')
                if version=='primary':
                    d=info['transitions'];u=info['methods']
                    check(eq(sum(d[q]for q in ('only_rc14','only_slope','both','neither')),area),'Area partition')
                    check(eq(d['only_rc14']+d['both'],u['Bent']['good'])and eq(d['only_slope']+d['both'],u['Slope']['good']),'Area crossings')
                    check(eq(d['gain_shared']-d['loss_shared'],u['Bent']['shared_good']-u['Slope']['shared_good']),'Shared crossing')
    result={}
    for group,keys in [('familiar',first),('other',set(sites)-first),('all',set(sites))]:
        rows=[sites[k]for k in sorted(keys)]
        obj=result[group]=dict(scans=len(keys),blocks=total(rows,'ct_blocks'),tiles=total(rows,'tiles'))
        for scope in ['all','far']:
            mask=[t['primary'][scope]for t in rows]
            v=obj[scope]={name:total([q['total']for q in mask],name)for name in ['area','shared']}
            for name in names:
                v[name]={metric:total([q['methods'][name]for q in mask],metric)for metric in 'good exact2 largest seen extreme shared_good shared_extreme safe_good'.split()}
                v[name]['alternate']=sum(t['alternate'][scope]['methods'][name]['good']for t in rows)
                v[name]['seconds']=total([t['seconds'][name]for t in rows],'seconds')
    valid=[]
    for roll,variants in study['references'].items():
        for key,record in variants.items():
            if record['anchors']<4:
                check('outcomes'not in record,'Invalid second reference')
                continue
            valid.append(roll)
            check(record['agreement']+record['shared_over8']<=record['compared']+1.e-8,'Second grid intersections')
            for m,b in record['outcomes'].items():
                check(0<=b['both']<=min(b['good_first'],b['good']) and max(b['good_first'],b['good'])<=b['intersects']<=record['compared']+1.e-8,'Second reference')
            result['paired_reference']=record
    check(valid==['PHerc0846B'],'Availability of both reference charts')
    out['large']=result
def audit_field(z,out):
    import statistics
    d=z['field_test']
    rows=d['rows']
    check(len(rows)==len({r['id']for r in rows})==90,'SD2 test entries')
    out['local_axes']={}
    for k,n in [('0332',43),('paris',47)]:
        roll=[r for r in rows if r['roll']==k]
        check(len(roll)==n==d[k]['n'],'Distinct fiber controls')
        for lim,label in [(0,'all'),(16,'interior'),(17,'inner27')]:
            for target in ('chord','line'):
                q=d[k][label][target]
                trials=[r[target]for r in roll if r['margin']>=lim and r[target]['ct'] is not None]
                check(len(trials)==q['n'],'Fiber reference support')
                if not trials:continue
                j='xyz'.index(q['axis'])
                for key,r in q['algorithms'].items():
                    vals=[a['axes'][j]if key=='fixed'else a[key]for a in trials]
                    check(all(0<=s<=90 for s in vals),'Axial direction domain')
                    check(abs(r['median']-statistics.median(vals))<=.000501,'Direction median')
                    check(r['within15']==sum(s<=15 for s in vals)and r['within30']==sum(s<=30 for s in vals),'Angle limits')
        marks=d[k]['all']['chord']['algorithms']
        out['local_axes'][k]=dict(n=n,ct15=marks['ct']['within15'],sd2_15=marks['sd2']['within15'],ct_median=marks['ct']['median'],sd2_median=marks['sd2']['median'])
def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--json',action='store_true',help='Show all checked comparisons')
    a=cli.parse_args()
    root=Path(__file__).resolve().parent
    files=inventory(root)
    result=audit(json.loads((root/'study.json').read_bytes()))
    if a.json:print(json.dumps(dict(files=files,results=result),indent=2))
    else:
        print('Verified',files,'files and',len(result),'groups of measurements.')
        print('Six guides per site | 60 s per scan after setup | sites, passing strips, B contacts, assigned mm^2')
        timed=result['first_guide']['main']['full']
        for name in ('RC11','RC12','RC13','Wide','Relay','RC14'):
            m=result['joint'][name]
            area=timed['Wide']['timed'][1]if name=='RC14'else timed[name]['timed'][0]
            print('%-14s %3d %4d %6d %9.3f'%('v5 extended'if name=='Wide'else name,m['sites'],m['strict95'],m['other'],area))
        print('One guide per site | replay | sites, mm^2 in time, mm^2 after full completion')
        for key,name in [('Slope','Ink Slope'),('Bent','RC14 recto')]:
            m=result['reused_sheets']['score_all'][key]
            print('%-14s %3d %9.3f %9.3f'%(name,m['read'][0],m['read'][1],m['good']))
        print('B contacts measure chart conflict. Neither comparison establishes a reading.')
        print('Use --json for all aggregate checks. See REPLAY.md to repeat inference.')
if __name__=='__main__':main()
