from tag_ui.views import TitleLine, model_choices, model_metadata_lines, model_summary, parse_titles, results_table, table_to_csv

PREDICTIONS = [
    {
        "title": "Parse JSON in Python",
        "threshold": 0.14,
        "tags": [{"tag": "python", "score": 0.912}, {"tag": "json", "score": 0.72}],
    },
    {"title": "Center a div", "threshold": 0.5, "tags": [{"tag": "css", "score": 0.5}]},
]


def test_parse_titles_strips_lines_and_drops_blank_ones():
    text = "  Parse JSON in Python  \n\n   \nCenter a div\r\n"
    assert parse_titles(text) == [TitleLine("Parse JSON in Python", None), TitleLine("Center a div", None)]


def test_parse_titles_reads_an_optional_threshold_after_the_last_bar():
    text = "Parse JSON | 0.3\nPipes a | b in bash\nOr | operator | 1\n| 0.5\n"
    assert parse_titles(text) == [
        TitleLine("Parse JSON", 0.3),
        TitleLine("Pipes a | b in bash", None),
        TitleLine("Or | operator", 1.0),
        TitleLine("| 0.5", None),
    ]


def test_parse_titles_of_blank_text_is_empty():
    assert parse_titles(" \n \n") == []


def test_results_table_has_one_row_per_title_in_input_order():
    table = results_table(PREDICTIONS)
    assert list(table.columns) == ["title", "threshold", "predicted tags"]
    assert table.to_dict("records") == [
        {"title": "Parse JSON in Python", "threshold": 0.14, "predicted tags": "python (0.91), json (0.72)"},
        {"title": "Center a div", "threshold": 0.5, "predicted tags": "css (0.50)"},
    ]


def test_table_to_csv_is_utf8_with_a_header_and_input_order():
    first = {"title": "Échapper un caractère en C#", "threshold": 0.3, "tags": [{"tag": "c#", "score": 0.8}]}
    csv = table_to_csv(results_table([first, *PREDICTIONS])).decode("utf-8")
    assert csv.splitlines() == [
        "title,threshold,predicted tags",
        "Échapper un caractère en C#,0.3,c# (0.80)",
        'Parse JSON in Python,0.14,"python (0.91), json (0.72)"',
        "Center a div,0.5,css (0.50)",
    ]


def test_model_choices_label_each_model_with_its_micro_f1_and_preselect_the_default():
    payload = {
        "default": "dl_model",
        "models": [
            {"name": "dl_model", "test_results": {"micro_f1": 0.5512, "macro_f1": 0.4}},
            {"name": "ml_model", "test_results": {"micro_f1": 0.53}},
            {"name": "new_model", "test_results": None},
        ],
    }
    choices = model_choices(payload)
    assert choices.names == ["dl_model", "ml_model", "new_model"]
    assert [choices.label(n) for n in choices.names] == [
        "dl_model (micro-F1 0.551)",
        "ml_model (micro-F1 0.530)",
        "new_model",
    ]
    assert choices.default_index == 0


def test_model_choices_preselect_the_default_wherever_it_is_listed():
    payload = {"default": "b", "models": [{"name": "a", "test_results": None}, {"name": "b", "test_results": None}]}
    assert model_choices(payload).default_index == 1


def test_model_summary_shows_micro_f1_data_version_training_date_and_algorithm():
    model = {
        "name": "logreg-20261214-1530",
        "test_results": {"micro_f1": 0.5251, "macro_f1": 0.45},
        "data_version": "v2",
        "trained_at": "2026-12-14T15:30:00+00:00",
        "algo": "logreg",
    }
    assert model_summary(model) == "micro-F1 0.525 · data v2 · 2026-12-14 · logreg"


def test_model_summary_leaves_out_missing_fields():
    assert model_summary({"name": "m", "test_results": None, "data_version": "v1", "algo": None}) == "data v1"
    assert model_summary({"name": "m", "test_results": {"micro_f1": 0.5}}) == "micro-F1 0.500"
    assert model_summary({"name": "m", "test_results": None}) == ""


def test_model_choices_label_each_model_with_its_summary():
    payload = {
        "default": "tfidf_logreg-v1",
        "models": [
            {
                "name": "tfidf_logreg-v1",
                "test_results": {"micro_f1": 0.532},
                "data_version": "v1",
                "trained_at": "2026-12-08T15:27:32+00:00",
                "algo": "logreg",
            },
        ],
    }
    assert model_choices(payload).label("tfidf_logreg-v1") == "tfidf_logreg-v1 (micro-F1 0.532 · data v1 · 2026-12-08 · logreg)"


def test_model_metadata_lines_name_each_known_field():
    model = {"data_version": "v2", "trained_at": "2026-12-14T15:30:00+00:00", "algo": None}
    assert model_metadata_lines(model) == ["Data version: v2", "Trained on: 2026-12-14"]
