'use strict';
const $ = id => document.getElementById(id);
const CLASSES=['Normal','COVID-19','Pneumonia viral','Outros'];
const CLASS_COLORS={'Normal':'#547A6E','COVID-19':'#2D4F56','Pneumonia viral':'#C4936A','Outros':'#6E4E3D'};
const methods = {basic:'Padronização básica',equalize:'Equalização global',clahe:'CLAHE'};
const labels = {painel:'Visão geral',analise:'Análise de imagem',comparacao:'Comparar imagens',historico:'Registros da sessão',biblioteca:'Biblioteca de estudo',projeto:'Sobre o projeto'};
let file=null, synthetic=false, result=null, modelAvailable=false, busy=false, zoom=1, revision=0;
let records=[];
try {const saved=JSON.parse(sessionStorage.getItem('pulmoscan-v2-records') || '[]'); if(Array.isArray(saved)) records=saved.filter(r=>r && typeof r.id==='string' && typeof r.filename==='string');} catch {}
const processedImages=new Set(records.filter(r=>!r.synthetic).map(r=>r.source_key));
const classifiedImages=new Map(records.filter(r=>r.prediction && !r.synthetic).map(r=>[r.source_key,r.prediction.class]));
const icons = name => `<svg aria-hidden="true"><use href="#i-${name}"/></svg>`;
const escapeHTML = value => String(value??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const number = (value,digits=1) => Number(value).toLocaleString('pt-BR',{minimumFractionDigits:digits,maximumFractionDigits:digits});
const sourceKey=()=>synthetic?'synthetic':`${file?.name}|${file?.size}|${file?.lastModified}`;

function navigate(view){
 if(!labels[view])view='painel';
 for(const section of document.querySelectorAll('.view'))section.hidden=section.id!==`view-${view}`;
 for(const button of document.querySelectorAll('[data-view]')){const active=button.dataset.view===view;button.classList.toggle('active',active);if(active)button.setAttribute('aria-current','page');else button.removeAttribute('aria-current');}
 $('page-label').textContent=labels[view];
 if(location.hash!==`#${view}`)history.replaceState(null,'',`#${view}`);
 if(view==='painel')updateDashboard();
 if(view==='historico')renderHistory();
 window.scrollTo({top:0,behavior:'instant'});
}
for(const button of document.querySelectorAll('[data-view]'))button.addEventListener('click',()=>navigate(button.dataset.view));
for(const button of document.querySelectorAll('[data-go]'))button.addEventListener('click',()=>navigate(button.dataset.go));
window.addEventListener('hashchange',()=>navigate(location.hash.slice(1)));
$('today').textContent=new Date().toLocaleDateString('pt-BR',{day:'numeric',month:'long',year:'numeric'});

function notify(text,error=false){$('message').textContent=text;$('message').classList.toggle('error',error);$('message').hidden=false;}
function setBusy(value){busy=value;for(const id of ['process-button','classify-button','example-button','method','clip-limit','tile-grid','image-file'])$(id).disabled=value;
 $('process-button').disabled=value||(!file&&!synthetic);$('classify-button').disabled=value||!file||!modelAvailable||synthetic;
 $('process-button').innerHTML=value?'Processando…':`${icons('scan')}Processar imagem`;}
function config(){return{method:$('method').value,clip_limit:Number($('clip-limit').value),tile_grid:Number($('tile-grid').value)};}
function markPending(){revision++;if(result){$('pending-label').hidden=false;$('save-button').disabled=true;$('export-button').disabled=true;$('download-image').disabled=true;}}
$('method').addEventListener('change',()=>{const m=$('method').value;$('clahe-controls').hidden=m!=='clahe';$('method-description').textContent={basic:'Mantém as intensidades; padroniza a entrada da imagem.',equalize:'Redistribui as intensidades do histograma global.',clahe:'Ajusta o contraste em pequenas regiões da imagem.'}[m];markPending();});
$('clip-limit').addEventListener('input',()=>{$('clip-value').textContent=number($('clip-limit').value);markPending();});
$('tile-grid').addEventListener('change',markPending);

function clearResult(){result=null;zoom=1;revision++;for(const id of ['original-image','processed-image']){$(id).hidden=true;$(id).removeAttribute('src');$(id).style.transform='';}for(const p of document.querySelectorAll('.image-placeholder'))p.hidden=false;for(const id of ['save-button','export-button','download-image','zoom-button','reset-zoom'])$(id).disabled=true;for(const id of ['metric-mean','metric-std','metric-entropy'])$(id).textContent='—';$('prediction-scores').hidden=true;$('heatmap-section').hidden=true;$('histogram').querySelectorAll('.hist-path').forEach(p=>p.remove());$('pending-label').hidden=true;$('analysis-note').value='';updateResultStatus();}
function selectFile(selected){if(busy)return;if(!selected)return;if(selected.size>12*1024*1024||!/^image\/(png|jpeg)$/.test(selected.type)){notify('Selecione um arquivo PNG ou JPEG de até 12 MB.',true);return;}file=selected;synthetic=false;clearResult();$('file-info').hidden=false;$('file-info').textContent=`${file.name} · ${number(file.size/1024,0)} KB`;$('viewer-caption').textContent='IMAGEM SELECIONADA';$('image-dimensions').textContent='';$('message').hidden=true;setBusy(false);runAnalysis(false);}
$('image-file').addEventListener('change',e=>selectFile(e.target.files[0]));
$('dropzone').addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();if(!busy)$('image-file').click();}});
for(const ev of ['dragenter','dragover'])$('dropzone').addEventListener(ev,e=>{e.preventDefault();if(!busy)$('dropzone').classList.add('dragover');});
for(const ev of ['dragleave','drop'])$('dropzone').addEventListener(ev,e=>{e.preventDefault();$('dropzone').classList.remove('dragover');if(ev==='drop'&&!busy)selectFile(e.dataTransfer.files[0]);});
$('example-button').addEventListener('click',()=>{file=null;synthetic=true;$('image-file').value='';clearResult();$('file-info').hidden=false;$('file-info').textContent='Fantoma matemático · imagem sintética';setBusy(false);runAnalysis(false);});
$('process-button').addEventListener('click',()=>runAnalysis(false));
$('classify-button').addEventListener('click',()=>runAnalysis(true));

async function runAnalysis(classify){
 if(busy||(!file&&!synthetic))return;
 const startedRevision=revision;setBusy(true);$('message').hidden=true;
 const data=new FormData();if(file)data.append('file',file);data.append('example',String(synthetic));for(const[k,v]of Object.entries(config()))data.append(k,v);data.append('classify',String(classify));
 try{const response=await fetch('/api/analyze',{method:'POST',body:data});const payload=await response.json();if(!response.ok)throw Error(typeof payload.detail==='string'?payload.detail:'Não foi possível processar a imagem.');if(revision!==startedRevision)return;result=payload;renderResult();if(!synthetic){processedImages.add(sourceKey());if(result.prediction)classifiedImages.set(sourceKey(),result.prediction.class);}updateDashboard();notify(synthetic?'Imagem sintética processada. Este exemplo não é uma radiografia clínica e não será classificado.':classify&&!payload.prediction?'O processamento foi concluído, mas o classificador está indisponível.':'Análise concluída. Explore os histogramas e salve suas observações.');}
 catch(error){notify(error.message||'Falha na comunicação com o servidor local.',true);}finally{setBusy(false);}
}

function renderResult(){
 for(const[id,key]of [['original-image','original'],['processed-image','processed']]){$(id).src=result[key];$(id).hidden=false;$(id).style.transform='';}
 for(const p of document.querySelectorAll('.image-placeholder'))p.hidden=true;zoom=1;
 $('viewer-caption').textContent=result.synthetic?'EXEMPLO SINTÉTICO · SEM DADOS CLÍNICOS':result.filename;
 $('image-dimensions').textContent=`${result.dimensions.width} × ${result.dimensions.height} px`;
 $('processed-caption').textContent=methods[result.config.method];
 $('metric-mean').textContent=number(result.after.mean);$('metric-std').textContent=number(result.after.std);$('metric-entropy').textContent=`${number(result.after.entropy,2)} bits`;
 $('pending-label').hidden=true;for(const id of ['save-button','export-button','download-image','zoom-button','reset-zoom'])$(id).disabled=false;
 drawHistogram(result.before.histogram,result.after.histogram);updateResultStatus();
}
function updateResultStatus(){
 const prediction=result?.prediction;
 $('prediction-scores').hidden=!prediction;$('heatmap-section').hidden=!prediction;
 if(prediction){$('result-badge').textContent='CLASSIFICAÇÃO EXPERIMENTAL';$('result-title').textContent=`Classe: ${prediction.class}`;$('result-description').textContent='Resultado do modelo para esta imagem. Os escores não são probabilidades clínicas calibradas.';$('prediction-scores').innerHTML=Object.entries(prediction.scores).map(([name,score])=>`<div class="score-row"><div><span>${escapeHTML(name)}</span><strong>${number(score*100)}%</strong></div><div class="score-track"><div class="score-fill" style="background:${CLASS_COLORS[name]||'#547A6E'};width:${Math.max(0,Math.min(100,score*100))}%"></div></div></div>`).join('');$('heatmap').src=prediction.heatmap;$('model-processing').textContent=`Entrada do modelo: ${methods[prediction.processing.method]}, conforme o treinamento. O mapa usa a entrada de 224 × 224 px.`;}
 else if(synthetic){$('result-badge').textContent='EXEMPLO SINTÉTICO';$('result-title').textContent='Explore o processamento.';$('result-description').textContent='Este fantoma matemático demonstra contraste e histogramas. Não é exame de paciente e não recebe classificação.';}
 else if(modelAvailable){$('result-badge').textContent='MODELO CARREGADO';$('result-title').textContent='Pronto para investigar.';$('result-description').textContent='Processe a imagem e solicite a classificação experimental. O modelo usará seu pré-processamento salvo.';}
 else{$('result-badge').textContent='MODELO NÃO CARREGADO';$('result-title').innerHTML='Primeiro, explore<br>a imagem.';$('result-description').textContent='O processamento está disponível. Para classificar, carregue um modelo treinado do projeto. Consulte o README.';}
}
function drawHistogram(before,after){
 const chart=$('histogram');chart.querySelectorAll('.hist-path').forEach(p=>p.remove());const max=Math.max(...before,...after,1);
 for(const[hist,color]of [[before,'#D4C8B5'],[after,'#547A6E']]){const path=document.createElementNS('http://www.w3.org/2000/svg','path');const points=hist.map((v,i)=>`${30+i/255*595},${115-v/max*100}`);path.setAttribute('d',`M30,115 L${points.join(' L')} L625,115 Z`);path.setAttribute('fill',color);path.setAttribute('fill-opacity','.24');path.setAttribute('stroke',color);path.setAttribute('stroke-width','1.2');path.classList.add('hist-path');chart.appendChild(path);}
}
$('zoom-button').addEventListener('click',()=>{zoom=zoom>=2?1:zoom+.5;applyZoom();});$('reset-zoom').addEventListener('click',()=>{zoom=1;applyZoom();});
function applyZoom(){for(const id of ['original-image','processed-image'])$(id).style.transform=`scale(${zoom})`;}
function download(blob,name){const url=URL.createObjectURL(blob);const a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
function exportJSON(value,name){download(new Blob([JSON.stringify(value,null,2)],{type:'application/json'}),name);}
function compactResult(){const{original,processed,prediction,...rest}=result;return{...rest,prediction:prediction?{class:prediction.class,scores:prediction.scores,processing:prediction.processing,note:prediction.note}:null};}
$('download-image').addEventListener('click',async()=>{if(!result)return;const response=await fetch(result.processed);download(await response.blob(),`pulmoscan-${result.config.method}.png`);});
$('export-button').addEventListener('click',()=>{if(!result)return;exportJSON({application:'PulmoScan',exported_at:new Date().toISOString(),...compactResult(),observations:$('analysis-note').value,scope:'Registro acadêmico; não constitui laudo médico.'},'pulmoscan-analise.json');});
$('save-button').addEventListener('click',()=>{if(!result)return;if(records.length>=100){notify('O limite de 100 registros desta sessão foi atingido. Exporte seus registros antes de iniciar outra sessão.',true);return;}const entry={id:crypto.randomUUID(),source_key:sourceKey(),timestamp:new Date().toISOString(),...compactResult(),observations:$('analysis-note').value.slice(0,3000),reviewed:false};records.push(entry);persistRecords();notify('Registro salvo nesta sessão, sem armazenar a imagem.');updateDashboard();});
function persistRecords(){try{sessionStorage.setItem('pulmoscan-v2-records',JSON.stringify(records));}catch{notify('O navegador não conseguiu persistir os registros. Exporte o JSON para preservá-los.',true);}}
function updateDashboard(){
 $('stat-total').textContent=processedImages.size;$('stat-classified').textContent=classifiedImages.size;$('stat-reviewed').textContent=records.filter(r=>r.reviewed).length;
 const counts=Object.fromEntries(CLASSES.map(name=>[name,0]));for(const value of classifiedImages.values())if(value in counts)counts[value]++;
 const total=Object.values(counts).reduce((a,b)=>a+b,0);$('distribution-total').textContent=total;$('classification-legend').innerHTML=CLASSES.map(name=>`<div class="legend-row"><span><i class="dot" style="background:${CLASS_COLORS[name]}"></i>${name}</span><strong>${counts[name]}</strong></div>`).join('');
 let angle=0;const stops=CLASSES.map(name=>{const start=angle;angle+=total?counts[name]/total*360:0;return `${CLASS_COLORS[name]} ${start}deg ${angle}deg`;});$('distribution-donut').style.background=total?`conic-gradient(${stops.join(',')})`:'conic-gradient(#E1E5DF 0deg 360deg)';
}
function renderHistory(){
 $('history-empty').hidden=records.length>0;$('history-body').innerHTML='';
 for(const entry of [...records].reverse()){const row=document.createElement('tr');row.innerHTML=`<td>${escapeHTML(entry.filename)}${entry.synthetic?' <span class="pill">SINTÉTICA</span>':''}<small>${escapeHTML(new Date(entry.timestamp).toLocaleString('pt-BR'))}</small><small>${escapeHTML(entry.observations)}</small></td><td>${escapeHTML(methods[entry.config?.method]||'—')}</td><td>${escapeHTML(entry.prediction?.class||'Não classificada')}</td><td>${entry.reviewed?'Revisado':'Pendente'}</td><td><button class="table-action" data-id="${escapeHTML(entry.id)}">${entry.reviewed?'Reabrir revisão':'Marcar revisado'}</button></td>`;row.querySelector('button').addEventListener('click',()=>{entry.reviewed=!entry.reviewed;persistRecords();renderHistory();updateDashboard();});$('history-body').appendChild(row);}
}
$('export-history').addEventListener('click',()=>exportJSON({application:'PulmoScan',exported_at:new Date().toISOString(),scope:'Registros acadêmicos da sessão, sem imagens.',records},'pulmoscan-registros.json'));

for(const key of ['a','b'])$('compare-'+key).addEventListener('change',async e=>{const f=e.target.files[0];if(!f)return;try{if(f.size>12*1024*1024)throw Error('Selecione uma imagem de até 12 MB.');const data=new FormData();data.append('file',f);data.append('method','basic');const response=await fetch('/api/analyze',{method:'POST',body:data});const payload=await response.json();if(!response.ok)throw Error(typeof payload.detail==='string'?payload.detail:'Imagem inválida.');$('compare-image-'+key).src=payload.original;$('compare-image-'+key).hidden=false;$('compare-empty-'+key).hidden=true;$('compare-note-'+key).value=f.name;}catch(error){$('compare-image-'+key).hidden=true;$('compare-empty-'+key).hidden=false;$('compare-empty-'+key).textContent=error.message;}});
$('comparison-zoom').addEventListener('input',()=>{const value=Number($('comparison-zoom').value);$('comparison-zoom-value').textContent=`${value}%`;for(const key of ['a','b'])$('compare-image-'+key).style.transform=`scale(${value/100})`;});

const library=[
 {title:'Radiografia do tórax',category:'FUNDAMENTOS',icon:'scan',summary:'Estruturas, projeções e limites da imagem radiográfica.',text:'A radiografia de tórax permite visualizar estruturas como pulmões, coração e ossos. A imagem é uma projeção bidimensional, com sobreposição de estruturas.',focus:'Na exploração de imagens, observe a orientação, o enquadramento e a exposição. Uma imagem rotulada como normal na base não demonstra ausência de todas as doenças.',source:'RadiologyInfo · Chest X-ray',url:'https://www.radiologyinfo.org/en/info/chestrad'},
 {title:'Pneumonia e imagem',category:'CONTEXTO DO PROJETO',icon:'book',summary:'O papel da radiografia e o significado dos rótulos da base.',text:'A radiografia pode fazer parte da investigação de pneumonia, junto com avaliação clínica e outros exames. O diagnóstico considera informações além da imagem.',focus:'Neste projeto, o modelo aprende a separar quatro rótulos do Dataset_PDI. Ele não identifica automaticamente o agente infeccioso nem demonstra generalização para outros hospitais.',source:'NHLBI · Pneumonia diagnosis',url:'https://www.nhlbi.nih.gov/health/pneumonia/diagnosis'},
 {title:'Contraste e CLAHE',category:'PROCESSAMENTO',icon:'chart',summary:'Como a equalização altera a distribuição de intensidades.',text:'A equalização global usa o histograma de toda a imagem. O CLAHE trabalha em regiões locais e limita a amplificação do contraste.',focus:'Compare histogramas e exemplos antes e depois. O efeito sobre a classificação precisa ser medido: uma transformação visualmente mais marcante pode piorar o desempenho.',source:'OpenCV · Histogram equalization',url:'https://docs.opencv.org/4.x/d5/daf/tutorial_py_histogram_equalization.html'},
 {title:'IA explicável e Grad-CAM',category:'INTERPRETABILIDADE',icon:'scan',summary:'Um mapa de influência para investigar decisões do modelo.',text:'Grad-CAM utiliza ativações de camadas convolucionais e gradientes de uma classe para produzir um mapa espacial de influência.',focus:'O mapa não é uma segmentação de lesão. Examine também falsos positivos e falsos negativos e verifique se o modelo usa bordas, texto ou outros padrões fora dos pulmões.',source:'Selvaraju et al. · Grad-CAM',url:'https://arxiv.org/abs/1610.02391'},
 {title:'Viés e origem dos dados',category:'AVALIAÇÃO',icon:'info',summary:'Por que resultados altos podem não se repetir em outra base.',text:'Um classificador pode aprender características de equipamentos e fontes de imagem associadas aos rótulos, em vez dos padrões pretendidos.',focus:'Separar pacientes, verificar duplicatas e investigar a origem dos dados são etapas essenciais. Teste externo é um passo posterior importante para avaliar generalização.',source:'DeGrave et al. · Shortcut learning',url:'https://www.nature.com/articles/s42256-021-00338-7'},
 {title:'Comparação de exames',category:'OBSERVAÇÃO',icon:'compare',summary:'Contexto, exames anteriores e limites da comparação visual.',text:'Relatórios radiológicos podem comparar um exame com imagens anteriores. A interpretação depende do contexto e da avaliação profissional.',focus:'A ferramenta de comparação deste MVP mostra dois arquivos independentemente. Ela não faz registro geométrico, não confirma que sejam do mesmo paciente e não mede progressão.',source:'RadiologyInfo · How to read your report',url:'https://www.radiologyinfo.org/en/info/article-chest-xray'}
];
function renderLibrary(){const query=$('library-search').value.toLocaleLowerCase('pt-BR').normalize('NFD').replace(/[\u0300-\u036f]/g,'');let count=0;$('library-grid').innerHTML='';library.forEach((article,index)=>{const text=`${article.title} ${article.category} ${article.summary}`.toLocaleLowerCase('pt-BR').normalize('NFD').replace(/[\u0300-\u036f]/g,'');if(!text.includes(query))return;count++;const card=document.createElement('article');card.className='panel library-card';card.innerHTML=`<div class="library-visual">${icons(article.icon)}</div><span class="pill">${article.category}</span><h2>${article.title}</h2><p class="muted">${article.summary}</p><button class="text-button">Explorar conteúdo</button>`;card.querySelector('button').addEventListener('click',()=>openArticle(index));$('library-grid').appendChild(card);});$('library-empty').hidden=count>0;}
function openArticle(index){const article=library[index];$('article-content').innerHTML=`<p class="eyebrow">${article.category}</p><h2>${article.title}</h2><p>${article.text}</p><h3>No nosso projeto</h3><p>${article.focus}</p><h3>Referência para aprofundar</h3><a class="source-link" href="${article.url}" target="_blank" rel="noopener noreferrer">${article.source}</a><p class="small">Material introdutório de estudo · referências consultadas em 29/11/2026.</p>`;$('article-dialog').showModal();}
$('library-search').addEventListener('input',renderLibrary);$('close-dialog').addEventListener('click',()=>$('article-dialog').close());$('article-dialog').addEventListener('click',e=>{if(e.target===$('article-dialog')){const rect=$('article-dialog').getBoundingClientRect();if(e.clientX<rect.left||e.clientX>rect.right||e.clientY<rect.top||e.clientY>rect.bottom)$('article-dialog').close();}});


async function initStatus(){try{const response=await fetch('/api/status');if(!response.ok)throw Error();const data=await response.json();modelAvailable=data.model.available;$('model-mini').textContent=modelAvailable?'Modelo disponível':'Modo de exploração';if(data.model.message.startsWith('Não foi possível')||data.model.message.startsWith('Modelo Keras não carregado'))notify(data.model.message,true);updateResultStatus();setBusy(false);}catch{$('model-mini').textContent='Servidor indisponível';notify('Não foi possível conectar ao servidor local. Confira se o projeto está em execução.',true);}}
renderLibrary();updateDashboard();navigate(location.hash.slice(1)||'painel');initStatus();
