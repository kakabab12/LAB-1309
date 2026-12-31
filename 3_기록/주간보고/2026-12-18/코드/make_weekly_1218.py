"""Weekly report of 12-18, built on the lab's weekly report file (title slide + one content slide).
Story (12/16 user: "관절 수 줄인거랑 사진 이거 써서"): fewer hand points like Point Policy, now also for the two-arm
control (12/11); the first 80 cm camera stand is printed and a webcam is on it; the second stand is printing (about 18 hours).
Next: set up the second stand and webcam; move the two arms with the fewer points (real hands, 12/11 log).
Pictures: 그림_손점.png (12/16 user: the stand webcam sees the nine points of both hands) and 그림_스탠드.png (the user's photo, stand only), made with fig_weekly_1218.py.
The photo is tall, so it stands in a column on the right and the text and the hand picture share the left.
Same steps as 12-11's make_weekly_1211.py."""
import sys
from pathlib import Path

from pptx import Presentation
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
SRC, OUT = Path(sys.argv[1]), HERE.parent / "주간보고_12_18_이지용.pptx"
DATE, NAME = "2026. 12. 18", "Jiyong Lee"

# Level 2 = the check-mark bullet of the lab template, no detail lines
PREVIOUS = [  # 12/10 user rule kept: no brackets, no numbers, simple
    (2, "Used fewer hand points, like Point Policy"),
    (2, "Mounted a webcam on the first 80 cm camera stand"),
    (2, "Started 3D-printing the second stand"),
]
NEXT = [
    (1, "I will set up the second stand and webcam"),
    (1, "I will move the two arms with the fewer points"),
]
SIZE = {0: 20, 1: 15, 2: 13, 3: 11.5}


def set_text(shape, text):
    p = shape.text_frame.paragraphs[0]
    p.runs[0].text = text
    for r in p.runs[1:]:
        r._r.getparent().remove(r._r)


def fill(shape, head, items):
    tf = shape.text_frame
    tf.clear()
    p = tf.paragraphs[0]
    r = p.add_run(); r.text = head; r.font.size = Pt(SIZE[0]); r.font.bold = True
    for lvl, text in items:
        p = tf.add_paragraph(); p.level = lvl
        r = p.add_run(); r.text = text; r.font.size = Pt(SIZE[lvl])


prs = Presentation(SRC)
s1, s2 = prs.slides[0], prs.slides[1]
set_text(next(sh for sh in s1.shapes if sh.has_text_frame and sh.text_frame.text.strip().startswith("2026")), DATE)
# The text boxes of the reference sit in mc:AlternateContent (math for "π0.5"); keep the plain p:sp of the Choice part
MC = "{http://schemas.openxmlformats.org/markup-compatibility/2006}"
for ac in list(s2.shapes._spTree.iter(MC + "AlternateContent")):
    sp = ac.find(MC + "Choice").find("{http://schemas.openxmlformats.org/presentationml/2006/main}sp")
    ac.addprevious(sp)
    ac.getparent().remove(ac)
shapes = list(s2.shapes)
set_text(next(sh for sh in shapes if sh.has_text_frame and sh.text_frame.text.strip() == "Seokhyeon Shin"), NAME)
prev = next(sh for sh in shapes if sh.has_text_frame and sh.text_frame.text.strip().startswith("Previous"))
nxt = next(sh for sh in shapes if sh.has_text_frame and sh.text_frame.text.strip().startswith("Next"))
for sh in shapes:  # the reference picture
    if sh.shape_type == 13:
        sh._element.getparent().remove(sh._element)
fill(prev, "Previous", PREVIOUS)
# White background whatever layout the slide ends up on: an editor may move it to the template's other master,
# whose picture (an old green campus design) then shows through. Hide master pictures and paint the slide white.
from lxml import etree
from pptx.oxml.ns import qn
s2._element.set("showMasterSp", "0")
_cSld = s2._element.find(qn("p:cSld"))
_cSld.insert(0, etree.fromstring('<p:bg xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
                                 'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><p:bgPr><a:solidFill>'
                                 '<a:srgbClr val="FFFFFF"/></a:solidFill><a:effectLst/></p:bgPr></p:bg>'))
fill(nxt, "Next", NEXT)
W, H = prs.slide_width, prs.slide_height
# Right column: the tall stand photo. Left: Previous / Next and, under them, the hand-point picture.
photo = s2.shapes.add_picture(str(HERE.parent / "그림_스탠드.png"), 0, Inches(0.95), height=H - Inches(1.2))
photo.left = W - photo.width - Inches(0.2)
LEFT_W = photo.left - Inches(0.35)
prev.left, prev.top, prev.width, prev.height = Inches(0.25), Inches(0.85), LEFT_W, Inches(1.5)
nxt.left, nxt.top, nxt.width, nxt.height = Inches(0.25), Inches(2.5), LEFT_W, Inches(0.8)
pic = s2.shapes.add_picture(str(HERE.parent / "그림_손점.png"), 0, Inches(3.55), height=H - Inches(0.25) - Inches(3.55))
if pic.width > LEFT_W:
    k = LEFT_W / pic.width
    pic.width, pic.height = int(pic.width * k), int(pic.height * k)
pic.left = int(Inches(0.25) + (LEFT_W - pic.width) / 2)  # middle of the left part
# The removed reference picture and the fallback pictures of its text boxes stay in the file through the
# slide's relationships; drop every picture the slide no longer shows
used = set(s2._element.xpath(".//@r:embed | .//@r:id | .//@r:link"))
for rId in [k for k, rel in s2.part.rels.items() if rel.reltype.endswith("/image") and k not in used]:
    s2.part.drop_rel(rId)
prs.core_properties.title = "Weekly Report " + DATE
prs.core_properties.author = ""
prs.core_properties.last_modified_by = ""
prs.save(OUT)
# docProps/app.xml keeps the slide titles of the reference file ("TitlesOfParts"); put this report's name there
import shutil, tempfile, zipfile
tmp = Path(tempfile.mkdtemp()) / "x.pptx"
with zipfile.ZipFile(OUT) as zi, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zo:
    for it in zi.infolist():
        data = zi.read(it.filename)
        if it.filename == "docProps/app.xml":
            data = data.decode("utf8").replace("Seokhyeon Shin", NAME).encode("utf8")
        zo.writestr(it, data)
shutil.move(tmp, OUT)
print("wrote", OUT, "hand picture %.2f x %.2f in, photo %.2f x %.2f in" % (pic.width / 914400, pic.height / 914400, photo.width / 914400, photo.height / 914400))
