# Publish checklist
Generated 2026-08-23 from a full-drive audit.

## Verdict

**public, code only**

Two-tower architecture (global image tower plus an OCR tower) for allergen detection is a real design worth writing up. It is also the direct predecessor of AllergistApp, so link the two.

## Do these before pushing

- [ ] products.jsonl.gz is roughly 9 GB. Exclude it and document the source.
- [ ] checkpoints/ holds three 300 MB Lightning checkpoints. Exclude them.
- [ ] If the product data came from Open Food Facts, credit it and honour the ODbL share-alike terms.

## Always, before the first push

- [ ] `git status` and read every path it lists. Do not `git add .` blind.
- [ ] `git log -p | grep -iE "api[_-]?key|secret|password|BEGIN .*PRIVATE KEY"` if history already exists.
- [ ] Confirm `.env.example` has placeholder values only.
- [ ] Confirm the README says what the project does in its first two lines.
