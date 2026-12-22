# Shared review assets

`wmdata-review-assets` is the small runtime asset package shared by the
independently installable WMData reviewers. It contains the Source Han Sans CN
font and its license so QC and hand-comparison wheels do not vendor identical
multi-megabyte files.

Install it before installing a reviewer directly from this checkout:

```bash
python -m pip install -e ./integrations/reviewers/assets
```
