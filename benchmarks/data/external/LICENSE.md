# Third-party data in `benchmarks/data/external/`

Files here are **not** generated. They are public datasets copied in unmodified, and they keep
their own licences, which differ from the repository's MIT licence. `benchmarks/data/generate.py`
copies them as they are, checks their SHA-256, and computes the ground truth of the `external`
tasks from them with pandas.

## `bank_marketing.csv`: Bank Marketing (UCI Machine Learning Repository)

| | |
|---|---|
| Source | <https://archive.ics.uci.edu/dataset/222/bank+marketing>: bank.zip → bank.csv inside the dataset archive |
| DOI | [10.24432/C5K306](https://doi.org/10.24432/C5K306) |
| Licence | [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/legalcode) |
| Creators | Sérgio Moro, Paulo Rita, Paulo Cortez |
| Changes | None to the content. The file was renamed from bank.csv to `bank_marketing.csv`, so the agent's table is called `bank_marketing`. |
| SHA-256 | `dc8d576e9bda0f41ee891251bd84bab9a39ce576cba715aac08adc2374a01fde` |
| Size | 461,474 bytes; 4,521 rows (a 10% random sample of the full 45,211-row bank-full.csv), 17 columns, `;`-separated |
| Retrieved | 2026-12-02 |

Citation requested by the creators:

> Moro, S., Rita, P., & Cortez, P. (2014). Bank Marketing [Dataset]. UCI Machine Learning
> Repository. https://doi.org/10.24432/C5K306

> S. Moro, R. Laureano and P. Cortez. Using Data Mining for Bank Direct Marketing: An
> Application of the CRISP-DM Methodology. In P. Novais et al. (Eds.), Proceedings of the
> European Simulation and Modelling Conference (ESM'2011), pp. 117-121, Guimarães, Portugal,
> October 2011. EUROSIS.

Each row is one client contacted during a Portuguese bank's phone campaigns for a term deposit,
May 2008 to November 2010. `y` records whether the client subscribed. `month` and `day` are the
last contact date with no year. `pdays` is -1 for clients not contacted in a previous campaign.
The data carries no direct identifiers (no names, contact details or account numbers).
