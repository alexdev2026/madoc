# Blind test: MADoc vs. original docstrings

**Share only `blind_test.html`.** The other files show which docstring is which.

| File | What it is |
| --- | --- |
| `blind_test.html` | The test. A single file that opens in any browser and needs no internet or installs. |
| `golden_dataset.json` | The golden dataset: 40 components from the 300-component sample with strong original docstrings. Each has its source, the original docstring and MADoc's docstring (run `madoc_agent_gemma-4-e2b_sample`). |
| `answer_key.json` | Which side, A or B, is MADoc for each item. **Keep it private.** |
| `build_golden.py` | Rebuilds all of the above from `data/` (`uv run python -m blind_test.build_golden`). |
| `template.html` | The page before the data is filled in. |
| `score_blind_test.py` | Scores the returned CSVs. Uses only the standard library. |

## Access keys (one per rater, 10 different items each)

| Key | Items |
| --- | --- |
| `amber-falcon-27` | G02 G22 G14 G25 G18 G07 G16 G36 G11 G12 |
| `cobalt-otter-58` | G05 G03 G31 G08 G39 G13 G29 G27 G15 G30 |
| `jade-heron-14` | G09 G24 G37 G38 G21 G32 G34 G01 G35 G40 |
| `ruby-lynx-93` | G33 G10 G04 G23 G20 G26 G19 G28 G06 G17 |

Each key shows MADoc as A on exactly 5 items and as B on the other 5, at random.

## For raters

Open `blind_test.html` in a browser and enter your key. For each item, click the docstring you prefer
(or press the A or B key). When all 10 are answered, click **Finish**. That downloads
`blind_test_<key>.csv`. Send that file back. Progress is saved in the browser, so you can stop and come back later.

## Scoring

```bash
python -m blind_test.score_blind_test path/to/returned_csvs/
```

It prints the share of times MADoc was preferred, overall and by rater, repository and component kind,
each with an exact two-sided sign test, and writes `blind_test_results.csv`.
