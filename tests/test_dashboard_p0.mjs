import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {execFileSync} from 'node:child_process';
import {resolve,dirname} from 'node:path';
import {fileURLToPath} from 'node:url';
import vm from 'node:vm';
import test from 'node:test';

const root=resolve(dirname(fileURLToPath(import.meta.url)),'..');
const html=readFileSync(resolve(root,'dashboard/index.html'),'utf8');
const script=html.match(/<script>([\s\S]*?)<\/script>/)[1];
const fixture=JSON.parse(execFileSync(resolve(root,'.venv/Scripts/python.exe'),
  ['-B','tests/test_dashboard_p0.py','--fixture-json'],
  {cwd:root,encoding:'utf8',env:{...process.env,PYTHONIOENCODING:'utf-8'}}));
function ui(){
  const elements=new Map();
  function element(selector){
    if(!elements.has(selector))elements.set(selector,{
      innerHTML:'',textContent:'',value:'',classList:{add(){},remove(){},toggle(){}},
      closest(){return {querySelector(){return element('thead')}}}
    });
    return elements.get(selector);
  }
  const context=vm.createContext({document:{querySelector:element,querySelectorAll:()=>[]},
    fetch:()=>new Promise(()=>{}),setTimeout(){},Date,console});
  new vm.Script(script).runInContext(context);
  return {context,element,run(code,data){context.payload=data;return vm.runInContext(code,context)}};
}

test('inline script syntax and Python-to-JS contract',()=>{
  const u=ui();u.run('graph(payload.graph);paths(payload.graph.paths);evidence(payload.passages)',fixture);
  assert.match(u.element('#evbody').innerHTML,/0\.60/);
  assert.match(u.element('#evbody').innerHTML,/100\.00%/);
  assert.match(u.element('thead').innerHTML,/Retrieval/);
  assert.match(u.element('thead').innerHTML,/Khớp trích dẫn/);
});

test('forward and reverse single-edge paths keep semantic direction',()=>{
  for(const [from,to,label] of [['A','B','xuôi'],['B','A','ngược']]){
    const u=ui(),p=structuredClone(fixture.graph.paths[0]);
    p.edges=[{...p.edges[0],traversal_from:from,traversal_to:to}];
    u.run('paths([payload])',p);const h=u.element('#pathlist').innerHTML;
    assert.match(h,/A<\/span><span class="arrow">→ first →<\/span><span class="node last">B/);
    assert.ok(h.includes('Duyệt: '+from+' → '+to+' ('+label+')'));
  }
});

test('mixed multi-edge path shows each label, direction, key, source and evidence',()=>{
  const u=ui();u.run('paths(payload.paths)',fixture.graph);let h=u.element('#pathlist').innerHTML;
  assert.match(h,/→ first →/);assert.match(h,/→ second →/);
  assert.match(h,/C<\/span><span class="arrow">→ second →<\/span><span class="node last">B/);
  for(const expected of ['Duyệt: A → B (xuôi)','Duyệt: B → C (ngược)','c1','c2','evidence one','evidence two','Edge key: 0','Edge key: 7','stored-id'])assert.ok(h.includes(expected),expected);
});

test('empty edges produce no invented SVG edges or path relationships',()=>{
  const u=ui(),g=structuredClone(fixture.graph);g.edges=[];g.paths[0].edges=[];
  u.run('graph(payload);paths(payload.paths)',g);
  assert.doesNotMatch(u.element('#graph').innerHTML,/class="kg-edge"|marker-end|liên quan/);
  assert.doesNotMatch(u.element('#pathlist').innerHTML,/class="arrow"/);
  assert.match(u.element('#pathlist').innerHTML,/Chưa có dữ liệu từng cạnh/);
});

test('SVG uses true subject and object, real edge keys and hover provenance',()=>{
  const u=ui();u.run('graph(payload)',fixture.graph);const h=u.element('#graph').innerHTML;
  assert.equal((h.match(/class="kg-edge"/g)||[]).length,2);
  for(const word of ['Chủ thể: C','Đối tượng: B','Edge key: 7','c1','c2','evidence two'])assert.ok(h.includes(word),word);
});

test('unknown scores and verdicts never default to zero; real zero remains zero',()=>{
  const u=ui();u.run('evidence(payload)',fixture.passages);const rows=u.element('#evbody').innerHTML.split('</tr>');
  assert.match(rows[1],/Chưa có/);assert.doesNotMatch(rows[1],/0\.00/);
  assert.match(rows[2],/0\.00/);
  u.run('evidence([{text:"x",quote_match:0,retrieval_score:null,score_kind:null,verification_verdict:null}])');
  assert.match(u.element('#evbody').innerHTML,/0\.00%/);
  assert.match(u.element('#evbody').innerHTML,/Chưa có/);
});

test('unknown edge provenance stays unknown and is not copied from another step',()=>{
  const u=ui(),p=structuredClone(fixture.graph.paths[0]);
  for(const field of ['chunk_id','pages','evidence','edge_key','edge_id'])p.edges[1][field]=null;
  u.run('paths([payload])',p);const second=u.element('#pathlist').innerHTML.split('Nguồn bước 2')[1];
  assert.match(second,/Chưa có/);assert.doesNotMatch(second,/evidence one|tr\. 1/);
});

test('parallel real edges remain distinct, missing graph edges are not drawn',()=>{
  const u=ui(),g=structuredClone(fixture.graph);
  g.edges.push({...g.edges[0],edge_key:9,relation:'parallel'});
  g.edges.push({...g.edges[0],edge_key:99,graph_present:false});
  u.run('graph(payload)',g);const h=u.element('#graph').innerHTML;
  assert.equal((h.match(/class="kg-edge"/g)||[]).length,3);assert.match(h,/parallel/);assert.doesNotMatch(h,/data-key="99"/);
});

test('stored content is escaped in edge provenance and evidence tables',()=>{
  const u=ui(),g=structuredClone(fixture.graph);g.edges[0].evidence='<script>alert(1)</script>';
  u.run('graph(payload)',g);assert.doesNotMatch(u.element('#graph').innerHTML,/<script>/);
  u.run('evidence([{text:"<img onerror=bad>",quote_match:null}])');assert.doesNotMatch(u.element('#evbody').innerHTML,/<img/);
});

test('retrieve-only state never claims an answer has been verified',()=>{
  const u=ui();u.run('render(payload,false)',{...fixture,answer:'',abstained:false,answered_at:'2026-11-03T00:00:00',diagnostics:{sources:3,verified:0}});
  assert.match(u.element('#answerCard').innerHTML,/Chỉ truy xuất — chưa kiểm chứng/);
  assert.doesNotMatch(u.element('#meta').innerHTML,/0\/3/);
});
