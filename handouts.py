"""Produce the conference poster and timed English presentation notes from measured runs."""
import json
import sys
from pathlib import Path
from xml.sax.saxutils import escape
import fitz
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

root=Path(__file__).resolve().parent
dest=Path(sys.argv[1]) if len(sys.argv)>1 else root/'deliverables'
dest.mkdir(exist_ok=True,parents=True)
repo='https://github.com/zw151-gif/elec576-imdb-sentiment'
def load(n):return json.loads((root/'results'/(n+'.json')).read_text())
l,t,b=[load(m) for m in ['lstm','tiny','base']]
a=load('analysis'); p=a['pairs']['lstm_base']
routing = load('cascade')
solo_lstm, solo_base = routing[:2]
mid = next(r for r in routing if r.get('nominal_budget') == .25 and r['policy'] == 'uncertainty')
control = next(r for r in routing if r.get('nominal_budget') == .25 and r['policy'] == 'random')
benchmark = load('robustness')
perf = benchmark['results']
target_pairs = {m: perf[m]['probes']['Opinion target']['both_correct'] for m in perf}

bacc=100*b['accuracy']; delta=100*p['delta']; bt=sum(i['train_seconds'] for i in b['history'])/60
fontroot=Path('/usr/share/fonts/truetype/dejavu')
for n,f in [('Body','DejaVuSans.ttf'),('Bold','DejaVuSans-Bold.ttf'),('Display','DejaVuSerif.ttf')]:
    pdfmetrics.registerFont(TTFont(n,str(fontroot/f)))
ink='#18313b'; muted='#486069'; teal='#126562'; blue='#324c87'; sand='#b25e36'; pale='#f5f4ee'
def c(s): return colors.HexColor(s)
W,H=1440,936
cv=canvas.Canvas(str(dest/'IMDb_Poster.pdf'),pagesize=(W,H))
cv.setTitle('Sentiment Analysis of Movie Reviews — BiLSTM and BERT')
def rect(x,y,w,h,fill):cv.setFillColor(c(fill));cv.rect(x,H-y-h,w,h,stroke=0,fill=1)
def line(x,y,z,co='#c9d3d0',lw=1):
    cv.setStrokeColor(c(co));cv.setLineWidth(lw);cv.line(x,H-y,z,H-y)
def text(x,y,txt,size=18,font='Body',co=ink):
    cv.setFont(font,size);cv.setFillColor(c(co));cv.drawString(x,H-y,txt)
def paragraph(x,y,width,txt,sz=16,leading=22,co=ink):
    for s in simpleSplit(txt,'Body',sz,width):
        text(x,y,s,sz,co=co);y+=leading
    return y
def section(x,y,s):text(x,y,s,19,'Bold',teal)
rect(0,0,W,H,'#fffefa');rect(0,0,W,173,ink)
text(43,57,'Sentiment analysis of movie reviews',41,'Display','#ffffff')
text(45,103,'26.1% sent to BERT: 87.50% accuracy, 67.4% lower mean latency. p95 rose from 75.5 to 77.3 ms.',21,'Body','#dee9e6')
text(45,145,'Zelin Liang   •   Ruohan Dong   •   Yiming Sun   •   Zeyuan Wang     |     Rice University',17,'Body','#e0efeb')
x0,x1,x2=44,503,967
w0,w1,w2=416,420,429
section(x0,219,'Abstract and motivation')
y=paragraph(x0,251,w0,'Does fine-tuning BERT-base buy enough correct decisions to justify the serving cost when a model sees only part of a review?')
y=paragraph(x0,y+11,w0,'A reviewer can praise the acting and dislike the movie. For long reviews, truncation can also remove the verdict.',16,22)
section(x0,463,'Data and selection')
line(x0,476,x0+w0)
text(x0,510,'50,000',32,'Bold',ink);text(x0+143,506,'labeled IMDb reviews',17)
text(x0,547,'22,500 fit  /  2,500 validation  /  25,000 test',15,'Bold')
text(x0,594,'What failed during training?',16,'Bold',teal)
paragraph(x0,625,w0,'BiLSTM training loss fell from 0.478 to 0.140, but validation accuracy on review endings fell from 86.12% to 83.60%. We retained epoch one.',15,21)
text(x0,727,'Next test',16,'Bold',teal)
paragraph(x0,751,w0,'Repeat the routing benchmark on fresh reviews under concurrent CPU traffic.',14,18)
section(x1,219,'Models and training')
for top,name,desc,ch in [(242,'GloVe BiLSTM','100d word vectors → 2 recurrent layers → masked mean pooling',teal),(330,'BERT-Tiny','2 encoder layers, 128 hidden units → pooled [CLS] → binary head',sand),(418,'BERT-base','12 encoder layers, 768 hidden units → pooled [CLS] → binary head',blue)]:
    rect(x1,top,5,72,ch)
    text(x1+16,top+19,name,19,'Bold',ch)
    paragraph(x1+16,top+44,w1-18,desc,14,19)
section(x1,542,'Which reviews need BERT?')
line(x1,554,x1+w1)
paragraph(x1,582,w1,f"On 128 synthetic contrast pairs, BERT-base solved {target_pairs['base']}/32 opinion-target pairs versus {target_pairs['lstm']}/32 for BiLSTM. Both versions must be correct.",15,21)
paragraph(x1,686,w1,f"On real reviews, only BERT-base was correct {p['right_only']:,} times. Only BiLSTM was correct {p['left_only']:,} times. Net gain: {p['right_only']-p['left_only']:,} correct decisions.",15,21)
section(x2,219,'Accuracy vs. mean CPU latency')
line(x2,231,x2+w2)
cv.drawImage(str(root/'paper/figures/deployment.png'),x2,H-447,width=w2,height=208,preserveAspectRatio=True,anchor='c',mask='auto')
y=paragraph(x2,462,w2,f"BERT-base minus BiLSTM: {delta:+.2f} percentage points (paired 95% interval {100*p['ci'][0]:.2f} to {100*p['ci'][1]:.2f}).",16,23)
section(x2,550,'CPU inference trade-off')
line(x2,562,x2+w2)
text(x2,588,'Model',13,'Bold')
text(x2+148,588,'p95 ms',13,'Bold')
text(x2+235,588,'Reviews/s',13,'Bold')
text(x2+345,588,'MiB',13,'Bold')
for i,(label,key) in enumerate([('BiLSTM','lstm'),('BERT-Tiny','tiny'),('BERT-base','base')]):
    row=613+i*26
    text(x2,row,label+' '+format(100*load(key)['accuracy'],'.1f')+'%',12)
    text(x2+148,row,f"{perf[key]['p95_ms']:.1f}",13)
    text(x2+235,row,f"{perf[key]['throughput']:.1f}",13)
    text(x2+345,row,f"{perf[key]['checkpoint_mib']:.1f}",13)
y=paragraph(x2,710,w2,'Separate 96-review standalone timing run. Four CPU threads. Throughput uses batches of 24. MiB is checkpoint size.',13,18)
rect(0,790,W,146,'#e9efeb')
text(44,821,'Selective inference on CPU',15,'Bold',teal)
paragraph(44,846,664,f"Route {100*mid['routed']/mid['total']:.1f}% to BERT: {100*mid['accuracy']:.2f}% accuracy vs. {100*control['accuracy']:.2f}% for random routing. Mean latency was {mid['mean_ms']:.1f} ms vs. {solo_base['mean_ms']:.1f} ms for always-BERT. The cascade p95 was {mid['p95_ms']:.1f} ms (1,000 timed requests).",14,19)
text(754,821,'References and code',15,'Bold',teal)
paragraph(754,846,638,'Maas et al. (ACL 2011), IMDb. Hochreiter & Schmidhuber (1997), LSTM. Pennington et al. (EMNLP 2014), GloVe. Devlin et al. (NAACL 2019), BERT. Turc et al. (2019), compact BERT.',12,17)
text(754,910,'github.com/zw151-gif/elec576-imdb-sentiment',14,'Bold',blue)
cv.linkURL(repo,(750,H-918,W-42,H-886),relative=0)
cv.showPage();cv.save()
doc=fitz.open(dest/'IMDb_Poster.pdf')
doc[0].get_pixmap(matrix=fitz.Matrix(3,3),alpha=False).save(dest/'IMDb_Poster.png')

def st(name,sz,lead,font='Body',color=ink,after=5):
    return ParagraphStyle(name,fontName=font,fontSize=sz,leading=lead,textColor=c(color),spaceAfter=after)
styles=[st('title',23,29,'Display',ink,12),st('head',13,17,'Bold',teal,5),st('body',10.2,15,'Body',ink,10)]
flow=[]
def add(i,s):flow.append(Paragraph(escape(s),styles[i]))
add(0,'IMDb sentiment classification')
add(1,'Five-minute poster presentation')
add(2,'Rehearsal script • Four speaking parts • Aim to finish by 4:45 and leave five minutes for questions.')
parts=[
('0:00–0:55   |   The question',"""Imagine reading a movie review that praises two actors, recommends another film, and ends by telling you to skip the one under review. Counting positive words could send you in exactly the wrong direction. And if you stop reading after the first paragraph, you may never see the verdict. We wanted to know how much a larger language model helps under that constraint. We compared a bidirectional LSTM, BERT-base, and a much smaller BERT model on the same IMDb reviews. Our research question combines accuracy and cost. How many decisions change when we switch models, and what does that change cost for a small CPU service?"""),
('0:55–2:05   |   The experiment',"""The corpus contains fifty thousand labeled reviews. We kept the original twenty-five thousand test reviews untouched for final scoring. From the training side, we set aside twenty-five hundred reviews for validation, evenly divided between labels. All three models therefore learned and were evaluated on the same review IDs. On the poster, the middle column shows what changed. We compared a recurrent model with a compact and a full-size Transformer. We gave each model ninety-six input positions. For BERT that leaves ninety-four pieces of actual text. More than nine out of ten reviews exceeded the available space. We trained on openings and used validation to choose both the training epoch and whether to read the beginning or the end at test time."""),
('2:05–3:35   |   What changed',f"""The upper-right plot shows mean CPU latency on a logarithmic scale against accuracy. Moving left saves time. Moving up gains correct decisions. The recurrent classifier reached 83.95 percent accuracy. BERT-Tiny reached 80.80 percent, and BERT-base reached {bacc:.2f} percent. Going from the LSTM to BERT-base changed accuracy by {delta:+.2f} percentage points. Because the models read the same reviews, we can follow each individual decision. BERT-base was the only one of the two to get {p['right_only']:,} reviews right. The reverse happened on {p['left_only']:,} reviews. A model with higher accuracy can still lose useful correct decisions when we switch. We measured CPU inference on four threads with the same review inputs, including tokenization. At the 95th percentile, a single review took {perf['lstm']['p95_ms']:.1f} milliseconds for BiLSTM and {perf['base']['p95_ms']:.1f} for BERT-base. We also measured batch throughput and checkpoint size. We then tested selective inference. We let the recurrent model handle confident cases and sent the rest to BERT. At the nominal quarter budget, accuracy reached {100*mid['accuracy']:.2f} percent, compared with {100*control['accuracy']:.2f} for the same number of randomly assigned BERT calls. Mean latency was {mid['mean_ms']:.1f} milliseconds versus {solo_base['mean_ms']:.1f} for always using BERT. The slowest requests still run both models."""),
('3:35–4:45   |   Reading the errors',f"""One positive reviewer said that the film deserved a theatrical release, criticized several competing horror movies, and still recommended the film. Both compact models called the review negative. Its entire text fit within the input budget, so in this example simply increasing the window would not restore missing information. The model needs to connect each opinion to the film it describes. In the 60-review excerpt audit, one reviewer explicitly called the film spectacular after criticizing a relationship. Both models saw the endorsement and still missed the rating label. We also built 128 matched pairs covering negation, mixed sentiment, opinion targets and irony cues. Correctness requires both versions in a pair. On the opinion-target pairs, BERT-base got {target_pairs['base']} of 32 fully correct, compared with {target_pairs['lstm']} for BiLSTM. These controlled examples show where models disagree even when both versions fit in the input window. Truncation remains a separate concern for long reviews. In the group under a hundred words, BERT-base reached {100*a['groups']['Under 100 words']['base']:.1f} percent. In reviews with at least three hundred words it reached {100*a['groups']['300+ words']['base']:.1f} percent. Those groups may differ in several ways. A cleaner follow-up would keep every review and every input budget fixed while comparing the opening, the ending, and a combination of both. That would test whether what we need is more text or a better choice of which text to read. Thank you.""")]
from reportlab.platypus import PageBreak
for i,(heading,body) in enumerate(parts):
    if i == 3:
        flow.append(PageBreak())
    add(1,heading)
    add(2,body)
add(0,'Questions to prepare for')
for q,ans in [
('How did you prevent information leakage?','Vocabulary counts and model fitting used 22,500 training reviews. We used the 2,500-review validation split for checkpoint and window selection. The test labels entered final scoring and descriptive analysis.'),
('Why 96 positions?','This was a compute-bounded comparison. It forces a clear choice of passage position. It is shorter than the maximum BERT supports and discards content from most reviews.'),
('Did you actually fine-tune BERT-base?',f"Yes. The full 12-layer base model was updated for two epochs at learning rate 2e-5 on all 22,500 fitting reviews. Validation selected epoch {b['best_epoch']} and its {b['best_window']} view."),
('How do you know you measured sarcasm?','We use controlled sentences with explicit irony cues and evaluate matched pairs. That measures this construction. Estimating sarcasm accuracy on natural IMDb reviews would require independent human annotation.'),
('What does the confidence interval cover?','It resamples paired review outcomes and describes sampling variability for these fitted models. It does not incorporate different random training seeds.'),
('How do we reproduce it?',repo+' contains download verification, training commands and evaluation code. The results package includes metrics and individual predictions.')]:
    add(1,q);add(2,ans)
SimpleDocTemplate(str(dest/'IMDb_Presentation_Notes.pdf'),pagesize=(612,792),topMargin=42,bottomMargin=37,leftMargin=48,rightMargin=48,title='IMDb presentation notes').build(flow)
