"""Weekly report of 12-31, built on the lab's weekly report file (title slide + one content slide).
Story (12/30 user): the 3D printer is installed in the lab; next is the real-robot test with the green block and the yellow pad.
The other two lines are the real-arm work since the last report: hand control on 12/18, shaking measured on 12/30.
Pictures: 그림_프린터.png (the user's photo) and 그림_다음시험.gif (simulation, moves in the slide show), made with fig_weekly_1231.py.
Same steps as 12-18's make_weekly_1218.py."""
import sys
from pathlib import Path

from pptx import Presentation
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
SRC, OUT = Path(sys.argv[1]), HERE.parent / "주간보고_12_31_이지용.pptx"
DATE, NAME = "2026. 12. 31", "Jiyong Lee"

# Level 2 = the check-mark bullet of the lab template, no detail lines
PREVIOUS = [  # user rule kept: no brackets, no numbers, simple
    (2, "Installed a 3D printer in the lab"),
    (2, "Moved the real robot arm with the fewer hand points"),
    (2, "Measured the shaking of the real robot arm"),
]
NEXT = [
    (1, "I will test the real robot with the green block and the yellow pad"),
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
# Text on top, the two pictures of the same height side by side under it
prev.left, prev.top, prev.width, prev.height = Inches(0.25), Inches(0.85), W - Inches(0.5), Inches(1.5)
nxt.left, nxt.top, nxt.width, nxt.height = Inches(0.25), Inches(2.45), W - Inches(0.5), Inches(0.8)
TOP, GAP = Inches(3.45), Inches(0.35)
photo = s2.shapes.add_picture(str(HERE.parent / "그림_프린터.png"), 0, TOP, height=H - TOP - Inches(0.25))
pic = s2.shapes.add_picture(str(HERE.parent / "그림_다음시험.gif"), 0, TOP, height=photo.height)
photo.left = int((W - photo.width - GAP - pic.width) / 2)
pic.left = photo.left + photo.width + GAP
photo.name, pic.name = "3D printer photo", "Next task in simulation"
photo._element.nvPicPr.cNvPr.set("descr", "New 3D printer in the lab, printing two green blocks")
pic._element.nvPicPr.cNvPr.set("descr", "Simulated robot arm puts a green block on a yellow pad")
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
print("wrote", OUT, "simulation %.2f x %.2f in, photo %.2f x %.2f in" % (pic.width / 914400, pic.height / 914400, photo.width / 914400, photo.height / 914400))
