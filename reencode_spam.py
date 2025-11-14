from pathlib import Path

src = Path("spam.csv")
if not src.exists():
    raise SystemExit("⚠️  spam.csv not found in current folder — make sure it’s there.")

print("🔄 Re-encoding spam.csv from latin-1 to UTF-8…")
text = src.read_text(encoding="latin-1")
src.write_text(text, encoding="utf-8")
print("✅ Re-encoded spam.csv successfully!")
