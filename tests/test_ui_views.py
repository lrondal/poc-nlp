from tag_ui.views import model_choices, parse_titles, results_table, table_to_csv

PREDICTIONS = [
    {"title": "Parse JSON in Python", "tags": [{"tag": "python", "score": 0.912}, {"tag": "json", "score": 0.72}]},
    {"title": "Center a div", "tags": [{"tag": "css", "score": 0.5}]},
]


def test_parse_titles_strips_lines_and_drops_blank_ones():
    text = "  Parse JSON in Python  \n\n   \nCenter a div\r\n"
    assert parse_titles(text) == ["Parse JSON in Python", "Center a div"]


def test_parse_titles_of_blank_text_is_empty():
    assert parse_titles(" \n \n") == []


def test_results_table_has_one_row_per_title_in_input_order():
    table = results_table(PREDICTIONS)
    assert list(table.columns) == ["title", "predicted tags"]
    assert table.to_dict("records") == [
        {"title": "Parse JSON in Python", "predicted tags": "python (0.91), json (0.72)"},
        {"title": "Center a div", "predicted tags": "css (0.50)"},
    ]


def test_table_to_csv_is_utf8_with_a_header_and_input_order():
    table = results_table([{"title": "Échapper un caractère en C#", "tags": [{"tag": "c#", "score": 0.8}]}, *PREDICTIONS])
    csv = table_to_csv(table).decode("utf-8")
    assert csv.splitlines() == [
        "title,predicted tags",
        "Échapper un caractère en C#,c# (0.80)",
        'Parse JSON in Python,"python (0.91), json (0.72)"',
        "Center a div,css (0.50)",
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
