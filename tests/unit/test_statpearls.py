import io
import json
import tarfile

from claimsqa.corpora.sources import iter_documents, prepare_input
from claimsqa.corpora.statpearls import build_snippets, extract

ARTICLE = b"""<book-part><book-part-meta><title-group><title>Diabetes Mellitus</title></title-group>
</book-part-meta><body>
<sec><title>Introduction</title>
<p>Diabetes mellitus is a chronic metabolic disease characterized by elevated blood glucose that
results from defects in insulin secretion, insulin action, or both, and it affects millions of
people worldwide across all age groups and populations.</p>
<p>It is common.</p>
<p><bold>Type 1</bold></p>
<p>Type 1 diabetes results from autoimmune destruction of pancreatic beta cells, which leads to an
absolute deficiency of insulin and requires lifelong insulin replacement therapy for survival.</p>
<p>Type 2 diabetes is caused by insulin resistance together with relative insulin deficiency and is
strongly associated with obesity, physical inactivity, and family history of the disease, and it
accounts for the large majority of all diabetes cases in adults.</p>
<list><list-item><p>Polyuria</p></list-item><list-item><p>Polydipsia</p></list-item></list>
</sec></body></book-part>"""


def test_medrag_hierarchical_snippets():
    import xml.etree.ElementTree as ET
    s = extract(ET.fromstring(ARTICLE), "article-1")
    assert [x["id"] for x in s] == ["article-1_0", "article-1_1", "article-1_2"]
    # short paragraph merged into the previous snippet
    assert s[0]["title"] == "Diabetes Mellitus -- Introduction" and "It is common." in s[0]["content"]
    # the paragraph after a bold subtitle gets the subtitle in its title, the next one does not
    assert s[1]["title"] == "Diabetes Mellitus -- Introduction -- Type 1"
    assert s[2]["title"] == "Diabetes Mellitus -- Introduction"
    assert s[2]["content"].endswith("Polyuria Polydipsia")  # list merged into previous snippet
    assert s[0]["contents"] == "Diabetes Mellitus -- Introduction. " + s[0]["content"]


def test_snippets_from_tarball(tmp_path):
    tgz = tmp_path / "statpearls.tar.gz"
    with tarfile.open(tgz, "w:gz") as tf:
        info = tarfile.TarInfo("statpearls_NBK430685/article-1.nxml")
        info.size = len(ARTICLE)
        tf.addfile(info, io.BytesIO(ARTICLE))
    root = prepare_input("statpearls", tgz, tmp_path / "raw")
    assert json.loads((root / "_complete.json").read_text())["snippets"] == 3
    docs = list(iter_documents("statpearls", tmp_path / "raw", root))
    assert [d[0] for d in docs] == ["article-1_0", "article-1_1", "article-1_2"]
    assert docs[0][2].startswith("Diabetes Mellitus -- Introduction. ")
    assert build_snippets(tgz, root)["snippets"] == 3  # resumable: second call is a no-op


def test_textbook_txt_is_one_document(tmp_path):
    d = tmp_path / "medqa_en"
    d.mkdir()
    (d / "Anatomy_Gray.txt").write_text("Chapter one. The heart has four chambers.", encoding="utf-8")
    docs = list(iter_documents("textbooks", tmp_path, d))
    assert docs == [("Anatomy_Gray", "Anatomy Gray", "Chapter one. The heart has four chambers.")]


def test_find_textbooks_in_medqa_release(tmp_path):
    from claimsqa.corpora.sources import default_textbooks, find_textbooks
    en = tmp_path / "MedQA-textbooks" / "data_clean" / "textbooks" / "en"
    en.mkdir(parents=True)
    (en / "Anatomy_Gray.txt").write_text("x", encoding="utf-8")
    mac = tmp_path / "MedQA-textbooks" / "__MACOSX" / "data_clean" / "textbooks" / "en"
    mac.mkdir(parents=True)
    (mac / "._Anatomy_Gray.txt").write_text("junk", encoding="utf-8")
    assert find_textbooks(tmp_path / "MedQA-textbooks") == en
    assert find_textbooks(tmp_path) == en          # Kaggle mount adds a level
    assert default_textbooks(tmp_path) == en
