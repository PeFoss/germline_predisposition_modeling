"""The 18-model experiment matrix and descriptive model names."""

from __future__ import annotations

from dataclasses import dataclass
from .constants import BASE_TABLES, TABLE_CONFIGS


@dataclass(frozen=True)
class Experiment:
    name: str
    period: str
    use_ehr: bool = True
    use_survey: bool = True
    train_non_cancer: bool = False
    projection: bool = False
    tables: tuple[str, ...] = BASE_TABLES
    table_configuration: str | None = None

    @property
    def experiment_id(self):
        return f"{self.period}/{self.name}"


def build_experiments():
    periods = ("full_history", "pre_malignancy")
    experiments = [
        Experiment("baseline__conditions_drugs__survey__train_cancer__no_projection", period)
        for period in periods
    ]
    experiments.extend(
        [
            Experiment("survey_only__train_cancer", "shared_survey_controls", use_ehr=False, tables=()),
            Experiment(
                "survey_only__train_cancer_and_non_cancer",
                "shared_survey_controls",
                use_ehr=False,
                train_non_cancer=True,
                tables=(),
            ),
        ]
    )
    for period in periods:
        experiments.extend(
            [
                Experiment(
                    "conditions_drugs__no_survey__train_cancer__no_projection",
                    period,
                    use_survey=False,
                ),
                Experiment(
                    "conditions_drugs__survey__train_cancer_and_non_cancer__no_projection",
                    period,
                    train_non_cancer=True,
                ),
                Experiment(
                    "conditions_drugs__survey__train_cancer__projection_768_to_768",
                    period,
                    projection=True,
                ),
                *[
                    Experiment(
                        f"{name}__survey__train_cancer__no_projection",
                        period,
                        tables=tables,
                        table_configuration=name,
                    )
                    for name, tables in TABLE_CONFIGS.items()
                ],
            ]
        )
    assert len(experiments) == len({e.experiment_id for e in experiments}) == 18
    return experiments
