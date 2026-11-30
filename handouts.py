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
text(45,103,'A GloVe BiLSTM and two sizes of BERT under a 96-position input limit',24,'Body','#dee9e6')
text(45,145,'Zelin Liang   •   Ruohan Dong   •   Yiming Sun   •   Zeyuan Wang     |     Rice University',17,'Body','#e0efeb')
x0,x1,x2=44,503,967
w0,w1,w2=416,420,429
section(x0,219,'Question and motivation')
y=paragraph(x0,251,w0,'Does fine-tuning BERT-base buy enough correct decisions to justify its training cost when a model sees only part of a review?')
y=paragraph(x0,y+11,w0,'A reviewer can praise the acting and dislike the movie. For long reviews, truncation can also remove the verdict.',16,22)
section(x0,463,'Data and selection')
line(x0,476,x0+w0)
text(x0,510,'50,000',32,'Bold',ink);text(x0+143,506,'labeled IMDb reviews',17)
text(x0,547,'22,500 fit  /  2,500 validation  /  25,000 test',15,'Bold')
y=paragraph(x0,584,w0,'Use the official test split. Train on review openings, compare openings and endings on validation, and retain one checkpoint and one view per model.',16,23)
y=paragraph(x0,y+15,w0,'Over 91% of test reviews exceed the recurrent input limit. The BERT models can retain 94 content pieces plus two special tokens.',16,23)
section(x1,219,'Models and training')
for top,name,desc,ch in [(242,'GloVe BiLSTM','100d word vectors → 2 recurrent layers → masked mean pooling',teal),(330,'BERT-Tiny','2 encoder layers, 128 hidden units → pooled [CLS] → binary head',sand),(418,'BERT-base','12 encoder layers, 768 hidden units → pooled [CLS] → binary head',blue)]:
    rect(x1,top,5,72,ch)
    text(x1+16,top+19,name,19,'Bold',ch)
    paragraph(x1+16,top+44,w1-18,desc,14,19)
section(x1,552,'Where the models disagree')
line(x1,564,x1+w1)
y=paragraph(x1,598,w1,f"Only BERT-base is correct on {p['right_only']:,} test reviews. Only the BiLSTM is correct on {p['left_only']:,}. Both miss {p['both_wrong']:,}.",17,24)
y=paragraph(x1,y+17,w1,'A positive reviewer criticizes competing horror films and regrets the lack of a theatrical release. Both compact models predict negative even though they see the complete review.',15,21)
section(x2,219,'Results on 25,000 held-out reviews')
line(x2,231,x2+w2)
for i,(name,v,ch) in enumerate([('BiLSTM',100*l['accuracy'],teal),('BERT-Tiny',100*t['accuracy'],sand),('BERT-base',bacc,blue)]):
    top=251+i*62
    text(x2,top+16,name,16,'Bold',ch)
    cv.setFont('Bold',16);cv.setFillColor(c(ink));cv.drawRightString(W-44,H-top-16,f'{v:.2f}%')
    rect(x2,top+24,w2,10,'#e4e9e6');rect(x2,top+24,w2*v/100,10,ch)
y=paragraph(x2,462,w2,f"BERT-base minus BiLSTM: {delta:+.2f} percentage points (paired 95% interval {100*p['ci'][0]:.2f} to {100*p['ci'][1]:.2f}).",16,23)
section(x2,576,'Conclusion')
line(x2,587,x2+w2)
y=paragraph(x2,620,w2,f"BERT-base took {bt:.1f} minutes of CPU fitting, compared with 1.4 for the BiLSTM and 2.1 for BERT-Tiny. Fit time excludes evaluation.",16,22)
y=paragraph(x2,y+14,w2,'A matched opening-plus-ending window would test whether retaining both ends recovers lost sentiment evidence at the same width.',15,21)
rect(0,790,W,146,'#e9efeb')
text(44,821,'Abstract',15,'Bold',teal)
paragraph(44,846,664,f'Three classifiers used matched reviews and a shared position limit. BERT-base achieved {bacc:.2f}% test accuracy, the BiLSTM 83.95%, and BERT-Tiny 80.80%. Review-level predictions reveal distinct errors beyond the aggregate scores.',13,19)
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
('0:00–0:55   |   The question',"""Imagine reading a movie review that praises two actors, recommends another film, and ends by telling you to skip the one under review. Counting positive words could send you in exactly the wrong direction. And if you stop reading after the first paragraph, you may never see the verdict. We wanted to know how much a larger language model helps under that constraint. We compared a bidirectional LSTM, BERT-base, and a much smaller BERT model on the same IMDb reviews. Our research question combines accuracy and cost. How many decisions change when we switch models, and how much training time does that change require?"""),
('0:55–2:05   |   The experiment',"""The corpus contains fifty thousand labeled reviews. We kept the original twenty-five thousand test reviews untouched for final scoring. From the training side, we set aside twenty-five hundred reviews for validation, evenly divided between labels. All three models therefore learned and were evaluated on the same review IDs. On the poster, the middle column shows what changed. The LSTM uses pretrained GloVe word vectors and averages the recurrent states. The BERT models use a classification token and update all their pretrained layers. The tiny version has two encoder layers; the base version has twelve. We gave each model ninety-six input positions. For BERT that leaves ninety-four pieces of actual text. More than nine out of ten reviews exceeded the available space. We trained on openings and used validation to choose both the training epoch and whether to read the beginning or the end at test time."""),
('2:05–3:35   |   What changed',f"""The bars on the right show the held-out results. The recurrent classifier reached 83.95 percent accuracy. BERT-Tiny reached 80.80 percent, and BERT-base reached {bacc:.2f} percent. Going from the LSTM to BERT-base changed accuracy by {delta:+.2f} percentage points. Because the models read the same reviews, we can follow each individual decision. BERT-base was the only one of the two to get {p['right_only']:,} reviews right. The reverse happened on {p['left_only']:,} reviews. A model with higher accuracy can still lose useful correct decisions when we switch. We also measured CPU fitting time. The recurrent run took about a minute and a half, the tiny model a little over two minutes, and BERT-base about {bt:.1f} minutes. These are training-loop times. They exclude downloads, preprocessing and evaluation, and the thread counts differ. They describe the cost of our runs, rather than the time a production service would need to score new reviews."""),
('3:35–4:45   |   Reading the errors',f"""One positive reviewer said that the film deserved a theatrical release, criticized several competing horror movies, and still recommended the film. Both compact models called the review negative. Its entire text fit within the input budget, so in this example simply increasing the window would not restore missing information. The model needs to connect each opinion to the film it describes. On the other hand, truncation is a plausible concern for longer reviews. In the group under a hundred words, BERT-base reached {100*a['groups']['Under 100 words']['base']:.1f} percent. In reviews with at least three hundred words it reached {100*a['groups']['300+ words']['base']:.1f} percent. Those groups may differ in several ways. A cleaner follow-up would keep every review and every input budget fixed while comparing the opening, the ending, and a combination of both. That would test whether what we need is more text or a better choice of which text to read. Thank you.""")]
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
('How do you know you measured sarcasm?','The qualitative examples illustrate plausible readings. The quantitative cue groups identify observable words such as negation or contrast markers. A sarcasm accuracy estimate would require independent human annotation.'),
('What does the confidence interval cover?','It resamples paired review outcomes and describes sampling variability for these fitted models. It does not incorporate different random training seeds.'),
('How do we reproduce it?',repo+' contains download verification, training commands and evaluation code. The results package includes metrics and individual predictions.')]:
    add(1,q);add(2,ans)
SimpleDocTemplate(str(dest/'IMDb_Presentation_Notes.pdf'),pagesize=(612,792),topMargin=42,bottomMargin=37,leftMargin=48,rightMargin=48,title='IMDb presentation notes').build(flow)
