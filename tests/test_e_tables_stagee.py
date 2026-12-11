"""E2 table writer must keep a column that appears only on a later row."""

from experiments.e_tables import write_csv


def test_write_csv_keeps_a_column_added_on_a_later_row(tmp_path):
    path = tmp_path / "rows.csv"
    write_csv(
        path,
        [{"algo": "mc", "seed": "0"}, {"algo": "mc", "seed": "mean", "censoring_rate": "1.000"}],
        header="# probe\n",
    )
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "# probe"
    assert lines[1].split(",") == ["algo", "seed", "censoring_rate"]
    assert lines[3].split(",")[-1] == "1.000"
