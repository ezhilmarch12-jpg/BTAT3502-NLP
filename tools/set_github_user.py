"""Replace the placeholder GitHub username in every notebook and Markdown file.

Usage:  python tools/set_github_user.py <your-github-username> [repo-name]
The slide decks and PDF handouts also contain the links: regenerate or edit them after running this.
"""
import pathlib
import sys

if len(sys.argv) < 2:
    sys.exit(__doc__)
user = sys.argv[1]
repo = sys.argv[2] if len(sys.argv) > 2 else "BTAT3502-NLP"
root = pathlib.Path(__file__).resolve().parents[1]
for path in list(root.rglob("*.ipynb")) + list(root.rglob("*.md")):
    text = path.read_text(encoding="utf-8")
    new = text.replace("your-github-username", user).replace("/BTAT3502-NLP", f"/{repo}")
    if new != text:
        path.write_text(new, encoding="utf-8")
        print("updated", path.relative_to(root))
