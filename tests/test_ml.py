import pandas as pd
import pytest
from pathlib import Path
import ml_utils
import prep
import tickets
import train


@pytest.fixture(scope="module")
def customers():
    return prep.clean_customers(prep.load_raw("data/customers.csv"))


def test_clean_customers_row_count(customers):
    assert len(customers) == 600


def test_threshold_equal_counts_as_churn():
    assert ml_utils.apply_threshold([0.5]) == [1]


def test_clean_text():
    assert tickets.clean_text("Net NOT working!!") == "net not working"


def test_baseline_model(customers):
    X_train, X_test, y_train, y_test = train.split_data(customers)
    model = train.DummyClassifier(strategy="most_frequent")
    pipe = train.build_pipeline(model).fit(X_train, y_train)
    assert train.evaluate(pipe, X_test, y_test)["accuracy"] == 0.733


def test_encode_labels():
    assert ml_utils.encode_labels(["Yes", " no ", "YES", "No"]) == [1, 0, 1, 0]
    with pytest.raises(KeyError):
        ml_utils.encode_labels(["maybe"])


def test_clean_customers_input_not_mutated(customers):
    original = customers.copy()
    prep.clean_customers(customers)
    pd.testing.assert_frame_equal(customers, original)


def test_clean_customers_types(customers):
    assert str(customers["tenure_months"].dtype) == "int64"
    assert str(customers["churned"].dtype) == "int64"
    assert len(customers["plan"].unique()) == 3


def test_churn_rate_payment_mode(customers):
    rates = prep.churn_rate_by(customers, "payment_mode")
    assert rates["AutoPay"] == 15.9
    assert rates["Cash"] == 37.9
    assert rates["UPI"] == 23.8


def test_support_calls_churn_rates(customers):
    rates = prep.churn_rate_by(customers, "support_calls_last_3m")
    assert rates.to_dict()[0] == 17.5
    assert rates.to_dict()[6] == 66.7


def test_split_rows(customers):
    X_train, X_test, y_train, y_test = train.split_data(customers)
    assert len(X_train) == 450
    assert len(X_test) == 150
    assert y_test.sum() == 40


def test_evaluate_expected_logistic(customers):
    X_train, X_test, y_train, y_test = train.split_data(customers)
    pipe = train.build_pipeline(train.LogisticRegression(max_iter=1000)).fit(X_train, y_train)
    metrics = train.evaluate(pipe, X_test, y_test)
    assert metrics["accuracy"] == 0.8
    assert metrics["confusion"] == [[105, 5], [25, 15]]


def test_group_report_hidden_case():
    report = train.group_report(
        [1, 0, 0, 1, 1], [1, 1, 0, 0, 1], ["B", "A", "A", "B", "B"]
    )
    assert report.loc["A"].tolist() == [2, 0.0, 50.0, 0.0]
    assert report.loc["B"].tolist() == [3, 100.0, 66.7, 0.667]


def test_split_and_scale():
    X = [[float(i), float(i * i)] for i in range(40)]
    y = [0] * 28 + [1] * 12
    a, b, c, d, scaler = ml_utils.split_and_scale(X, y)
    assert len(a) == 30
    assert len(b) == 10
    assert sum(d) == 3
    assert a.mean(axis=0).round(6).tolist() == [0.0, 0.0]


def test_confusion_counts():
    y_true = [1, 0, 1, 1, 0, 0, 1, 0]
    y_pred = [1, 0, 0, 1, 1, 0, 0, 0]
    assert ml_utils.confusion_counts(y_true, y_pred) == (3, 1, 2, 2)


def test_precision_recall():
    y_true = [1, 0, 1, 1, 0, 0, 1, 0]
    y_pred = [1, 0, 0, 1, 1, 0, 0, 0]
    assert ml_utils.precision_recall(y_true, y_pred) == (0.667, 0.5)
    assert ml_utils.precision_recall([1, 1, 0], [0, 0, 0]) == (0.0, 0.0)


def test_f1():
    assert ml_utils.f1(1.0, 0.5) == 0.667
    assert ml_utils.f1(0.667, 0.5) == 0.572
    assert ml_utils.f1(0, 0) == 0.0


def test_threshold_extra_values():
    assert ml_utils.apply_threshold([0.2, 0.5, 0.71]) == [0, 1, 1]
    assert ml_utils.apply_threshold([0.3, 0.29], 0.3) == [1, 0]


def test_ticket_model_accuracy():
    df = pd.read_csv("data/tickets.csv")
    model, metrics, X_test, y_test = tickets.train_and_evaluate(df)
    assert len(X_test) == 60
    assert metrics["accuracy"] == 0.967
    assert metrics["macro_f1"] == 0.963


def test_top_words_and_predict_ticket():
    df = pd.read_csv("data/tickets.csv")
    model = tickets.build_text_model().fit(df["text"], df["category"])
    words = tickets.top_words(model, "no_connection", 5)
    assert words[:2] == ["internet", "no"]
    assert "no internet" in words
    assert tickets.predict_ticket(model, "hello")[0] == "needs_human"


# AI-assisted (Gemini), checked by me.
def test_prep_main_uses_tmp_path(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    source = Path(__file__).resolve().parents[1] / "data" / "customers.csv"
    pd.DataFrame(prep.load_raw(source)).to_csv(
        tmp_path / "data/customers.csv", index=False
    )
    assert prep.main(["data/customers.csv"]) == 0
    captured = capsys.readouterr()
    assert "Raw rows: 621" in captured.out
    assert (tmp_path / "out/customers_clean.csv").exists()
    assert (tmp_path / "out/eda.png").exists()


def test_ticket_usage_exits_without_text(capsys):
    assert tickets.main([]) == 1
    assert 'Usage: python tickets.py "<ticket text>"' in capsys.readouterr().err
