"""Replace the Zenodo DOI in the final submission files with a newly reserved DOI.

Usage: python set_new_zenodo_doi.py 10.5281/zenodo.NEWDOI [submission_folder]
Updates: Manuscript.docx, Cover_Letter.docx, Declarations_Snapp_字段文本.txt
"""
import os, sys
import docx

OLD = "10.5281/zenodo.23572389"

def patch_docx(path, new):
    d = docx.Document(path)
    n = 0
    for p in d.paragraphs:
        if OLD in p.text:
            tpl = p.runs[0] if p.runs else None
            for r in list(p.runs):
                r.text = ""
            run = p.add_run(p.text.replace(OLD, new))
            if tpl is not None:
                run.font.name = tpl.font.name
                run.font.size = tpl.font.size
                run.bold = tpl.bold
            n += 1
    if n:
        d.save(path)
    return n

def main():
    if len(sys.argv) < 2:
        print("Usage: python set_new_zenodo_doi.py 10.5281/zenodo.XXXXXXX")
        return 1
    new = sys.argv[1].strip()
    root = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(os.path.abspath(__file__))
    total = 0
    for f in ["Manuscript.docx", "Cover_Letter.docx"]:
        p = os.path.join(root, f)
        if os.path.exists(p):
            total += patch_docx(p, new)
            print("patched", p)
    for f in ["Declarations_Snapp_字段文本.txt"]:
        p = os.path.join(root, f)
        if os.path.exists(p):
            s = open(p, encoding="utf-8").read()
            open(p, "w", encoding="utf-8").write(s.replace(OLD, new))
            print("patched", p)
    print("done, files updated:", total)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
