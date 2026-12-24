<!--
Release notes template, for the GitHub release of the PUBLIC repository
(Zenodo copies this text into the archived record). Keep it short: what a user
notices, not the commit list. Fill from the "## Unreleased" section of
CHANGELOG.md, then delete these comments.
-->

## vX.Y.Z — <one-line headline>

**What's new**

- <user-visible change, one line each; link the docs page when there is one>
- <...>

**Fixes**

- <...>

**Deck compatibility**

<!-- One of the two lines, from the commit messages since the last release. -->
- The CASE0 deck is unchanged: results are comparable with vA.B.C.
- The CASE0 deck changed (<what: contact, material, default>): results are not
  comparable with vA.B.C. See CHANGELOG.md.

**Install / upgrade**

```bash
git clone --branch vX.Y.Z https://github.com/BL-96/OpenTevar.git
pip install -r requirements.txt
python examples/CASE0/run_case0.py ../CASE0_run   # must end with "matches expected.json"
```

**Cite**: <DOI badge / Zenodo concept DOI> — see `CITATION.cff`.
