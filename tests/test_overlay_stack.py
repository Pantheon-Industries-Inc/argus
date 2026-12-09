"""Protect sensor placement and timing without moving existing overlays."""
import shutil
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).parent
SOURCE = HERE.parent / 'board/index.html'
pytestmark = pytest.mark.skipif(not shutil.which('node'), reason='no node')


# A small DOM boundary for exercising the real timeline with retained node identities.
CARD_DOM = r'''
const cardDocument = () => {
 const children=[];
 const strip={hidden:true,append(card){children.push(card);},
  get innerHTML(){return children.map(c=>`<div data-sensor-finding="${c.dataset.sensorFinding}">${c.innerHTML}</div>`).join('');},
  querySelectorAll(){return [...children];},
  querySelector(selector){const id=selector.match(/="(\d+)"/)[1];return children.find(c=>c.dataset.sensorFinding===id)||null;}};
 const createElement=()=>{
  const phase={textContent:'',classList:{toggle(){}}};
  return {dataset:{},innerHTML:'',querySelector:()=>phase,querySelectorAll:()=>[],
   remove(){children.splice(children.indexOf(this),1);}};
 };
 return {strip,createElement};
};
'''


def test_new_onsets_replace_older_findings_without_changing_source_intervals():
    script = r'''
const assert = require('assert');
const {src} = require(process.argv[1])();
const begin = src.indexOf('// ================= sensor evidence:');
const end = src.indexOf('// ================= touch:', begin);
const api = new Function('esc', 'fmtT', src.slice(begin,end)
  + 'return {sensorEvidence,displayGripFindings,gripFindingStripHtml};')(String,String);
const findings = JSON.parse(process.argv[2]).findings;
const E = api.sensorEvidence({sensor_evidence:{version:1,findings}});
assert.deepEqual(api.displayGripFindings(E,.9),[], 'do not announce future observations');
let shown = api.displayGripFindings(E,2.46244);
assert.deepEqual(shown.map(f=>[f.findingIndex,f.phase]),[[1,'Now'],[0,'Now']],
  'the hold remains until its two-second minimum while the transient is introduced');
assert.equal(shown[0].end,2.595846,'presentation does not change the source interval');
assert(api.gripFindingStripHtml(shown[0]).includes('2.595846'));
shown = api.displayGripFindings(E,2.76247);
assert.deepEqual(shown.map(f=>[f.findingIndex,f.phase]),[[1,'Earlier'],[0,'Now']]);
assert.deepEqual(api.displayGripFindings(E,3).map(f=>f.findingIndex),[1],
  'the superseded hold cannot return after its minimum');
assert.deepEqual(api.displayGripFindings(E,4.4),[], 'the transient expires two seconds after its onset');
assert.deepEqual(api.displayGripFindings(E,6),[], 'ended findings do not persist indefinitely');
assert.deepEqual(api.displayGripFindings(E,.9),[], 'seeking backwards clears retained findings');
const rejected = api.sensorEvidence({sensor_evidence:{version:1,findings:
  findings.map(f=>({...f,review_status:'rejected'}))}});
assert.deepEqual(api.displayGripFindings(rejected,2.46244),[], 'human rejection stays authoritative');
// Equal inspection times still refer to different findings and must remain selectable.
const {strip,createElement}=cardDocument();
const buttons=[0,1].map(i=>({dataset:{gripFinding:String(i),evidenceT:'2.46244',evidencePause:'true'},
  setAttribute(k,v){this[k]=v;}}));
const callbacks=new Map();
const doc={createElement,getElementById:id=>id==='grip-finding-overlay'?strip:null,
  querySelectorAll:q=>['[data-evidence-t]','[data-grip-finding]'].includes(q)?buttons:[]};
const interactive=new Function('esc','fmtT','document',src.slice(begin,end)
  +'return {sensorEvidence,setupSensorEvidence};')(String,String,doc);
const pair=interactive.sensorEvidence({sensor_evidence:{version:1,findings:
  findings.map(f=>({...f,inspect_s:2.46244}))}});
let placements=0,seeks=0;
const wire=interactive.setupSensorEvidence(pair,()=>seeks++,(el,event,fn)=>callbacks.set(el,fn),()=>{},
  null,null,()=>placements++);
wire.sync(2.46244);assert.deepEqual(buttons.map(b=>b['aria-pressed']),['false','true']);
callbacks.get(buttons[0])();assert.deepEqual(buttons.map(b=>b['aria-pressed']),['true','false']);
wire.sync(2.48);assert.deepEqual(buttons.map(b=>b['aria-pressed']),['true','false'],
 'playing through concurrent findings preserves the selected active evidence');
wire.sync(3.02);assert.deepEqual(buttons.map(b=>b['aria-pressed']),['false','true'],
 'selection expires with its display window instead of keeping a stale overlay');
callbacks.get(buttons[1])();assert.deepEqual(buttons.map(b=>b['aria-pressed']),['false','true']);
const previousSeeks=seeks,previousPlacements=placements;
callbacks.get(strip)({target:{closest:()=>({dataset:{sensorFinding:'1'}})}});
assert.deepEqual(buttons.map(b=>b['aria-pressed']),['false','true']);
assert.equal(seeks,previousSeeks+1,'each visible card replays its own finding');
assert.equal(placements,previousPlacements,'replaying an already visible card does not rebuild it');
wire.sync(2.46244);assert.equal(placements,previousPlacements,'unchanged findings do not reschedule');
// Replaying the earlier finding from later playback must preserve explicit selection.
wire.sync(7);
callbacks.get(buttons[0])();assert.deepEqual(buttons.map(b=>b['aria-pressed']),['true','false']);
assert(strip.innerHTML.includes(findings[0].headline),'backward replay selects the clicked finding');
'''
    subprocess.run(['node', '-e', CARD_DOM + script, str(HERE / 'page_functions.js'),
                    (HERE / 'fixtures/overlapping_sensor_findings.json').read_text()], check=True)


def test_sensor_cards_take_the_margins_or_a_column_clear_of_the_middle_or_the_band_under_a_small_frame():
    script = r"""
const assert=require('assert');
const {src,piece}=require(process.argv[1])(process.argv[2]);
const consts=src.match(/^const OV_[^\n]*$/gm).join('\n');
const geometry=new Function(consts+piece('overlayDockGrid')+piece('overlayDockGeometry')+'return overlayDockGeometry;')();
// a 640 x 480 frame with a 36px top row, a caption band from y 370 and the player's controls under it, no margins
const image={l:0,t:0,w:640,h:480},band={x:0,top:486,w:640};
const left=geometry({image,top:44,bottom:362,reserved:640*36+300*80,side:'left',band,most:3});
assert.equal(left.mode,'over');
assert.deepEqual(left.slots.map(s=>[s.x,s.y]),[[12,44],[12,122],[12,200]],'three slots down the left edge');
assert(left.slots.every(s=>s.w===201&&s.x+s.w<=640/3),'each slot stays out of the middle third');
const right=geometry({image,top:44,bottom:362,reserved:0,side:'right',band,most:3});
assert(right.slots.every(s=>s.x>=2*640/3),'a right-side preference takes the right edge');
// a card taller than a 70px slot makes every slot as tall as it, and the 30% budget sends the rest to the band
const tall=geometry({image,top:44,bottom:362,reserved:0,side:'left',band,most:4,heightAt:w=>w<250?140:110});
assert(tall.slots.every(s=>s.h>=(s.w<250?140:110)),'every slot holds the tallest card at its width');
assert.equal(tall.slots.length,4,'every note that can show has a slot');
assert(tall.slots.filter(s=>s.y>=486).length>=1,'what the image cannot hold goes to the band');
// the same frame drawn in a wider player: the 280px black margins beside it take the notes, and none sits on the image
const wide=geometry({image:{l:280,t:0,w:640,h:480},margins:[{x:12,y:12,w:256,h:390},{x:932,y:12,w:256,h:390}],
  top:44,bottom:362,reserved:0,side:'left',band:{x:0,top:486,w:1200},most:5});
assert.equal(wide.mode,'margin');
assert.equal(wide.slots.length,5);
assert(wide.slots.every(s=>s.x+s.w<=280||s.x>=920),'no slot covers the image while the margins hold them');
assert(wide.slots.slice(0,5).every(s=>s.y<486),'the margins hold all five');
// a phone's 358 x 201 frame has no room beside its middle: the notes sit in the band under it, one slot each
const phone=geometry({image:{l:0,t:0,w:358,h:201},top:44,bottom:123,reserved:0,side:'left',band:{x:0,top:207,w:358},most:4});
assert.equal(phone.mode,'band');
assert.equal(phone.slots.length,4);
assert.equal(phone.bandH,4*(70+8)+8,'the band keeps the height of its rows for the whole episode');
assert(phone.slots.every(s=>s.y>=207),'no slot is drawn over the footage');
"""
    subprocess.run(['node', '-e', script, str(HERE / 'page_functions.js'), str(SOURCE)], check=True)


def test_anomalous_contact_updates_without_changing_numeric_profiles():
    script = r'''
const fs=require('fs'),assert=require('assert');
const s=fs.readFileSync(process.argv[1],'utf8');
const begin=s.indexOf('// ================= sensor evidence:'),end=s.indexOf('// ================= touch:',begin);
const overlay={innerHTML:'',classList:{active:false,toggle(k,v){this.active=v;}}};
const now={innerHTML:''};
const doc={getElementById(id){return id==='sensor-overlay'?overlay:id==='sensor-evidence-now'?now:null;},
  querySelectorAll(){return [];}};
const api=new Function('esc','fmtT','document',s.slice(begin,end)
  +'return {sensorEvidence,setupSensorEvidence};')(String,String,doc);
const E=api.sensorEvidence({contacts:[{id:'slip',start_s:1,end_s:2,shown:true,
  seen:{slip:'yes',touch_seen:'yes'}}]});
const wire=api.setupSensorEvidence(E,()=>{},()=>{},()=>{});
wire.sync(0);assert.equal(overlay.classList.active,false);
wire.sync(1.2);assert.equal(overlay.classList.active,true,
  'slip entry changes overlay despite empty stable profile HTML');
assert(overlay.innerHTML.includes('Slip reported'));
wire.sync(0);assert.equal(overlay.classList.active,false,'backward seek removes stale slip');
wire.sync(1.2);wire.sync(3);assert.equal(overlay.classList.active,false,'event exit removes slip');
const ordinary=api.sensorEvidence({contacts:[{id:'ordinary',start_s:1,end_s:2,shown:true,
  seen:{touch_seen:'yes'}}]});
api.setupSensorEvidence(ordinary,()=>{},()=>{},()=>{}).sync(1.2);
assert.equal(overlay.classList.active,false,'ordinary contact does not add a redundant warning');
'''
    subprocess.run(['node', '-e', CARD_DOM + script, str(SOURCE)], check=True)


def test_concurrent_findings_and_a_quality_warning_share_the_video_without_a_carousel():
    script = r"""
const fs=require('fs'),assert=require('assert');
const src=fs.readFileSync(process.argv[1],'utf8');
const begin=src.indexOf('// ================= sensor evidence:'),end=src.indexOf('// ================= touch:',begin);
const {strip,createElement}=cardDocument(),detail={innerHTML:''};
const doc={createElement,getElementById:id=>id==='grip-finding-overlay'?strip:id==='sensor-evidence-now'?detail:null,querySelectorAll:()=>[]};
const api=new Function('esc','fmtT','document',src.slice(begin,end)
 +'return {sensorEvidence,setupSensorEvidence,displayGripFindings,gripFindingDetailHtml,gripFindingStripHtml};')(String,t=>t.toFixed(1)+'s',doc);
const findings=JSON.parse(fs.readFileSync(process.argv[2],'utf8')).findings;
const verbose={...findings[0],claim:'The repeated excursions are consistent with changing contact or loading during the held-object motion. Unknown response polarity and occluded contact geometry prevent identifying tighter grip, looser grip, or a surface tap.'};
const projected=api.sensorEvidence({sensor_evidence:{version:1,findings:[verbose]}}).insights[0];
assert(!api.gripFindingStripHtml(projected).includes(verbose.claim),'physical interpretation is not an automatic video caption');
assert(api.gripFindingDetailHtml(projected).includes(verbose.claim),'the complete interpretation remains inspectable');
const concise='Two drops and rebounds occur while the block remains held.';
assert(api.gripFindingStripHtml({...projected,overlayDetail:concise}).includes(concise),'explicit overlay copy remains intact');
assert(!api.gripFindingStripHtml({...projected,overlayDetail:''}).includes('gf-detail'),'an explicitly empty overlay caption does not fall back to prose');

const E=api.sensorEvidence({sensor_evidence:{version:1,findings},tactile_qc:{version:1,warnings:[
 {start_s:2.4,end_s:2.6,headline:'Touch and video clocks disagree',detail:'Measured offset exceeds the review threshold.'},
 {start_s:2.4,end_s:2.6,headline:'Rejected warning',review_status:'rejected'}
]}});
const original=JSON.stringify(E),wire=api.setupSensorEvidence(E,()=>{},()=>{},()=>{},null,null,()=>{
 if(strip.innerHTML.includes('data-sensor-finding')) assert(!strip.hidden,'new cards must be measurable when placement runs');
});
wire.sync(1.1);assert(strip.innerHTML.includes(findings[0].headline));
const heldCard=strip.querySelector('[data-sensor-finding="0"]');
const heldMarkup=heldCard.innerHTML;
wire.sync(2.46244);
assert.equal(strip.querySelector('[data-sensor-finding="0"]'),heldCard,'introducing a new finding must retain the earlier DOM node');
assert.equal(heldCard.innerHTML,heldMarkup,'an accompanying card cannot restart the retained card or its plots');
assert(strip.innerHTML.includes(findings[0].headline),'the long hold gets its full two-second minimum');
assert(!strip.innerHTML.includes(findings[0].detail),'full reasoning stays in the evidence panel');
assert(strip.innerHTML.includes(findings[1].headline));
assert(strip.innerHTML.includes('Touch and video clocks disagree')&&strip.innerHTML.includes('Measured offset exceeds the review threshold.'));
assert.equal((strip.innerHTML.match(/data-sensor-finding=/g)||[]).length,3,'two findings and the quality warning share the video');
assert(!strip.innerHTML.includes('data-overlay-finding')&&!strip.innerHTML.includes('gf-pager'),'no unseen finding is behind a selector');
assert(!strip.innerHTML.includes('Rejected warning'));
const paused=strip.innerHTML;wire.sync(2.46244);assert.equal(strip.innerHTML,paused,'paused playback has no independent presentation clock');
wire.sync(2.76247);assert(strip.querySelectorAll().some(c=>c.querySelector('.gf-phase').textContent==='Earlier'),'retained findings are distinguished from source-active findings');
wire.sync(3.1);assert(!strip.innerHTML.includes(findings[0].headline),'the superseded hold stays retired');
wire.sync(4.1);assert.equal((strip.innerHTML.match(/data-sensor-finding=/g)||[]).length,2);
wire.sync(4.5);assert(strip.hidden,'minimum presentation time does not create unbounded persistence');
const stopped=strip.innerHTML;wire.sync(4.5);assert.equal(strip.innerHTML,stopped);
wire.reset(0);assert(strip.hidden,'replay clears previously displayed findings');
wire.reset(4.5);assert(strip.hidden,'a seek does not revive expired findings');
wire.sync(2.46244);const lastDetail=detail.innerHTML;wire.sync(20);assert(strip.hidden);
assert.equal(detail.innerHTML,lastDetail,'retiring an overlay does not reset its evidence');
assert.equal(JSON.stringify(E),original,'rendering never changes annotations');
// Real OpenTouch subsecond intervals each receive two seconds, with source timestamps intact.
const short=api.sensorEvidence({grip_evidence:{version:1,findings:[
 {start_s:1.79971,end_s:2.2663,headline:'Pressure shifts across the thumb',detail:'Compared with the start, one part of the thumb presses harder and a nearby part presses less.'},
 {start_s:2.13298,end_s:3.23281,headline:'Pressure shifts toward the index fingertip',detail:'Pressure shifts along the index finger toward the fingertip area.'}
]}});
const fast=api.setupSensorEvidence(short,()=>{},()=>{},()=>{});
fast.sync(1.9);assert(strip.innerHTML.includes(short.insights[0].detail));
fast.sync(2.2);assert.equal((strip.innerHTML.match(/data-sensor-finding=/g)||[]).length,2);
fast.sync(2.4);assert.equal((strip.innerHTML.match(/data-sensor-finding=/g)||[]).length,2);
assert(strip.querySelectorAll().some(c=>c.querySelector('.gf-phase').textContent==='Earlier'));
fast.sync(3.8);assert.equal((strip.innerHTML.match(/data-sensor-finding=/g)||[]).length,1);
assert(!strip.innerHTML.includes(short.insights[0].detail),'the earlier card retires at onset plus two seconds');
fast.sync(4.14);assert(strip.hidden);
// Long intervals yield to later onsets after their two-second minimum.
const timeline=api.sensorEvidence({grip_evidence:{version:1,findings:[
 {start_s:1.5,end_s:10,headline:'Hold continues',detail:'First long observation.'},
 {start_s:2.7,end_s:10,headline:'Pressure increases',detail:'Second long observation.'},
 {start_s:3,end_s:10,headline:'Contact shifts',detail:'Third long observation.'},
 {start_s:3,end_s:10,headline:'State changes',detail:'Same onset, separate evidence.'},
 {start_s:3.8,end_s:4.1,headline:'Brief release',detail:'A genuine subsecond observation.'}
]}});
const shownAt=t=>api.displayGripFindings(timeline,t).map(f=>f.headline);
assert.deepEqual(shownAt(2.69),['Hold continues']);
assert.deepEqual(shownAt(2.7),['Pressure increases','Hold continues']);
assert.deepEqual(shownAt(3.1),['Contact shifts','State changes'],'at most two finding cards share the video');
assert.deepEqual(shownAt(3.5),['Contact shifts','State changes']);
assert.deepEqual(shownAt(3.85),['Brief release','Contact shifts'],'the newest onset takes a place on the video');
assert.deepEqual(shownAt(4.05),['Brief release','Contact shifts']);
assert.deepEqual(shownAt(4.7),['Brief release','Contact shifts'],'a displaced card does not come back');
assert.deepEqual(shownAt(5.1),['Brief release']);
assert.deepEqual(shownAt(5.8),[],'the subsecond finding also receives two seconds');
assert.deepEqual(shownAt(7),[],'superseded long intervals never return');
fast.dispose();
wire.dispose();
"""
    subprocess.run(['node', '-e', CARD_DOM + script, str(SOURCE), str(HERE / 'fixtures/overlapping_sensor_findings.json')], check=True)


def test_the_end_of_playback_keeps_the_cards_its_final_moment_calls_for():
    script = r"""
const fs=require('fs'),assert=require('assert');
const src=fs.readFileSync(process.argv[1],'utf8');
const begin=src.indexOf('// ================= sensor evidence:'),end=src.indexOf('// ================= touch:',begin);
const {strip,createElement}=cardDocument();
const doc={createElement,getElementById:id=>id==='grip-finding-overlay'?strip:null,querySelectorAll:()=>[]};
const api=new Function('esc','fmtT','document',src.slice(begin,end)
 +'return {sensorEvidence,setupSensorEvidence};')(String,String,doc);
const data={duration_s:4.2,sensor_evidence:{version:1,findings:[
 {start_s:0.5,end_s:0.9,headline:'Early grip change',adds_beyond_video:true},
 {start_s:3.8,end_s:4.166001,headline:'Regional response falls',adds_beyond_video:true}]}};
const original=JSON.stringify(data),media=new EventTarget();
media.currentTime=4.182665;media.ended=false;
const on=(el,type,fn)=>{if(el.addEventListener)el.addEventListener(type,fn);};
const wire=api.setupSensorEvidence(api.sensorEvidence(data),()=>{},on,()=>{},data,null,()=>{},media);
const shown=()=>[...strip.querySelectorAll('[data-sensor-finding]')].map(c=>c.dataset.sensorFinding).sort();
wire.sync(media.currentTime);assert.deepEqual(shown(),['1'],'the final short event receives its presentation minimum');
media.ended=true;media.dispatchEvent(new Event('ended'));
assert.deepEqual(shown(),['1'],'the end of playback keeps the card the final frame shows');
wire.sync(media.currentTime);assert.deepEqual(shown(),['1'],'a late timeupdate keeps the same card');
assert.ok(!shown().includes('0'),'a card whose window closed long before the end stays gone');
media.ended=false;media.currentTime=0;wire.reset(0);assert(strip.hidden,'replay starts from the timeline, not the last frame');
wire.sync(3.9);assert(!strip.hidden,'replay and paused inspection still show their source event');
assert.equal(JSON.stringify(data),original,'media state does not rewrite annotation timestamps');
wire.dispose();
"""
    subprocess.run(['node', '-e', CARD_DOM + script, str(SOURCE)], check=True)


def test_static_camera_order_matches_retained_scene_presentation(tmp_path):
    from board import static
    import json
    qa = tmp_path / 'qa'
    qa.mkdir()
    label = {'_meta': {'episode_id': 'retained'}, 'dataset': 'controlled', 'episode_prompt': 'Controlled camera check',
             'camera_views': ['exo', 'left'], 'camera_labels': ['Touch', 'Wrist'],
             'camera_presentation': {'exo': {'role': 'tactile'}, 'unshown1': {'role': 'scene'}},
             'unshown_cameras': [{'view': 'unshown1', 'name': 'Scene', 'why': 'not selected'}],
             'completion': {'completed_at_s': 1, 'task_completed': 'success'}}
    (qa / 'retained.json').write_text(json.dumps(label))
    assert static.shown_cams(label) == ['unshown1', 'left', 'exo']
    (episode,) = static.plan(qa, tmp_path / 'clips')
    assert list(episode['media']) == ['unshown1', 'left', 'exo']
    assert episode['media']['unshown1']['main']
    assert 'unshown1|1000' in episode['frames']
    assert label['camera_views'] == ['exo', 'left']


def test_retained_scene_clip_size_keeps_original_model_query_clock(tmp_path):
    from board import clips
    import json
    import numpy as np
    episode = tmp_path / 'episode_a'
    episode.mkdir()
    sources = {'exo': {'packed': str(tmp_path / 'touch.mp4'), 'base_s': 0, 'n_frames': 3}}
    context = {'episode_id': 'episode_a', 'fps': 10, 'state_kind': 'none', 'real_times': 'times.npz',
        'cameras': {'exo': {'name': 'pad_camera', 'role': 'tactile_image'}},
        'unshown_cameras': [{'name': 'retained_camera', 'packed': str(tmp_path / 'scene.mp4'),
                            'n_frames': 4, 'fps': 10, 'start_s': .2}]}
    (episode / 'sources.json').write_text(json.dumps(sources))
    np.savez(episode / 'times.npz', exo=np.array([0, .11, .24]))
    (episode / 'context.json').write_text(json.dumps(context))
    unknown = {job[-1]: job for job in clips.episode_jobs(episode, tmp_path / 'clips', True)}
    assert unknown['exo'][5] is True and unknown['unshown1'][5] is False
    context['unshown_cameras'][0]['role'] = 'scene_camera'
    (episode / 'context.json').write_text(json.dumps(context))
    before = {name: (episode / name).read_bytes() for name in ('context.json', 'sources.json', 'times.npz')}
    qualified = {job[-1]: job for job in clips.episode_jobs(episode, tmp_path / 'clips', True)}
    assert qualified['exo'][5] is False and qualified['unshown1'][5] is True
    np.testing.assert_array_equal(qualified['exo'][9], unknown['exo'][9])
    np.testing.assert_array_equal(qualified['exo'][9], [0, .11, .24])
    assert qualified['unshown1'][6] == .2
    assert clips.main_cam(sources) == 'exo'
    assert {name: (episode / name).read_bytes() for name in before} == before


def test_dataset_and_license_urls_cannot_turn_into_executable_links():
    script = r'''
const assert=require('assert'),{piece}=require(process.argv[1])();
const api=new Function(piece('esc')+piece('safeExternalUrl')+piece('datasetSourceHtml')
 +'return {esc,safeExternalUrl,datasetSourceHtml};')();
assert.equal(api.esc("' onclick='x"),'&#39; onclick=&#39;x');
for(const url of ['javascript:alert(1)','JaVaScRiPt:alert(1)','java\nscript:alert(1)','data:text/html,<script>x</script>']) {
 assert.equal(api.safeExternalUrl(url),'');
 assert(!api.datasetSourceHtml({name:'Dataset',license:'Public',hub:url,license_url:url}).includes('href='));
}
const html=api.datasetSourceHtml({name:'Dataset',license:'Public',hub:'https://example.com/data?q=a&b=c'});
assert(html.includes('href="https://example.com/data?q=a&amp;b=c"'));
'''
    subprocess.run(['node', '-e', script, str(HERE / 'page_functions.js')], check=True)


def test_temporary_frame_load_failure_retries_only_live_local_frames():
    script = r'''
const assert=require('assert'),{piece}=require(process.argv[1])();
(async()=>{
 let attempts=0,revoked=0,clock=0,hidden=true;
 const now={now:()=>clock},wait=(fn,ms)=>{clock+=ms;fn();};
 const urlApi=class extends URL{};
 urlApi.createObjectURL=()=> 'blob:ready';urlApi.revokeObjectURL=()=>revoked++;
 const image={tagName:'IMG',isConnected:true,currentSrc:'https://board.example/api/frame?id=x&t=1',
  src:'https://board.example/api/frame?id=x&t=1',
  closest:()=>({classList:{remove(name){assert.equal(name,'nofr');hidden=false;}}}),
  addEventListener(event,fn){if(event==='load')this.loaded=fn;}};
 const responses=[...Array.from({length:5},()=>({status:503,ok:false,headers:{get:()=> '1'}})),
  {status:200,ok:true,blob:async()=>({})}];
 const api=new Function('fetch','URL','location','setTimeout','Date',piece('retryFrameImage')+'return retryFrameImage;')(
  async()=>{attempts++;return responses.shift();},urlApi,{href:'https://board.example/',origin:'https://board.example'},wait,now);
 await api(image);assert.equal(attempts,6);assert.equal(image.src,'blob:ready');image.loaded();assert.equal(revoked,1);assert(!hidden,'recovered goal pixels must become visible');
 await api({...image,currentSrc:'https://external.example/api/frame?id=x'});assert.equal(attempts,6);
 await api({...image,isConnected:false});assert.equal(attempts,6);
 await api({...image,currentSrc:'https://board.example/media/missing.jpg'});assert.equal(attempts,6);
 assert.equal(clock,5000,'a normally busy renderer can recover after five seconds');
 let failures=0;clock=0;
 const down=new Function('fetch','URL','location','setTimeout','Date',piece('retryFrameImage')+'return retryFrameImage;')(
  async()=>{failures++;return {status:503,ok:false,headers:{get:()=> '100000'}};},urlApi,
  {href:'https://board.example/',origin:'https://board.example'},wait,now);
 await down({...image,src:'https://board.example/api/frame?id=other',currentSrc:'https://board.example/api/frame?id=other'});assert.equal(clock,30000,'retry window is bounded');assert(failures<=16,'busy responses do not cause a retry storm');
})().catch(error=>{console.error(error);process.exit(1);});
'''
    subprocess.run(['node', '-e', script, str(HERE / 'page_functions.js')], check=True)


def test_explicit_finding_survives_playback_beyond_its_automatic_onset_window():
    script = r'''
const assert=require('assert');
const {src}=require(process.argv[1])();
const begin=src.indexOf('// ================= sensor evidence:');
const end=src.indexOf('// ================= touch:',begin);
const {strip,createElement}=cardDocument(),callbacks=new Map();
const buttons=[0,1].map(i=>({dataset:{gripFinding:String(i),evidenceT:String(i?12:20),evidencePause:'true'},
 setAttribute(k,v){this[k]=v;}}));
const doc={createElement,getElementById:id=>id==='grip-finding-overlay'?strip:null,
 querySelectorAll:q=>['[data-evidence-t]','[data-grip-finding]'].includes(q)?buttons:[]};
const api=new Function('esc','fmtT','document',src.slice(begin,end)
 +'return {sensorEvidence,setupSensorEvidence};')(String,String,doc);
const E=api.sensorEvidence({sensor_evidence:{version:1,findings:[
 {start_s:10,end_s:30,inspect_s:20,headline:'Continuing hold',confidence:'medium',adds_beyond_video:true},
 {start_s:12,end_s:26,inspect_s:12,headline:'Later finding',confidence:'medium',adds_beyond_video:true}]}});
const wire=api.setupSensorEvidence(E,()=>{},(el,event,fn)=>callbacks.set(el,fn),()=>{});
wire.sync(20);assert.deepEqual(buttons.map(b=>b['aria-pressed']),['false','true']);
callbacks.get(buttons[0])();
wire.sync(20.04);assert.deepEqual(buttons.map(b=>b['aria-pressed']),['true','false'],
 'an explicit inspection survives its first playback frame while source evidence still applies');
wire.sync(29.9);assert.deepEqual(buttons.map(b=>b['aria-pressed']),['true','false']);
wire.sync(30.01);assert.equal(strip.hidden,true,
 'manual inspection expires at its actual finding end');
wire.sync(20);assert.deepEqual(buttons.map(b=>b['aria-pressed']),['false','true'],
 'automatic playback still replaces an earlier onset rather than resurrecting it');
'''
    subprocess.run(['node', '-e', CARD_DOM + script, str(HERE / 'page_functions.js')], check=True)
