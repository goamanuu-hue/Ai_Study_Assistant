import unittest

from pdf_grounding import (
    NOT_COVERED_MESSAGE,
    PDFPassage,
    answer_pdf_question,
    build_pdf_passages,
    parse_json_response,
    retrieve_passages,
    validate_coverage,
)


class PDFPassageTests(unittest.TestCase):
    def test_build_passages_preserves_pdf_filename_and_page_numbers(self):
        passages = build_pdf_passages(
            {"biology.pdf": "[Page 1]\nCells contain a nucleus.\n[Page 2]\n"
             "Mitochondria release energy."}
        )

        self.assertEqual(
            [(p.filename, p.page_number) for p in passages],
            [("biology.pdf", 1), ("biology.pdf", 2)],
        )

    def test_large_page_is_split_with_overlapping_context(self):
        text = " ".join(f"concept{i}" for i in range(90))
        passages = build_pdf_passages(
            {"notes.pdf": f"[Page 7]\n{text}"}, max_chars=120, overlap=30
        )

        self.assertGreater(len(passages), 1)
        self.assertTrue(all(p.page_number == 7 for p in passages))
        self.assertTrue(
            any(set(passages[0].text.split()) & set(p.text.split()) for p in passages[1:])
        )

    def test_retrieval_prioritizes_concept_across_different_wording(self):
        passages = build_pdf_passages({
            "science.pdf": (
                "[Page 1]\nPhotosynthesis uses light energy to convert water and "
                "carbon dioxide into glucose.\n"
                "[Page 2]\nThe cell membrane controls what enters and leaves a cell."
            )
        })

        retrieved = retrieve_passages(
            "Why is sunlight needed for photosynthesis?", passages
        )

        self.assertEqual(retrieved[0].page_number, 1)

    def test_coverage_validation_discards_unknown_passage_ids(self):
        passages = [
            PDFPassage("p1", "notes.pdf", 3, "The process uses heat."),
            PDFPassage("p2", "notes.pdf", 4, "It changes the material."),
        ]

        coverage, relevant, _ = validate_coverage(
            {
                "coverage": "FULLY_COVERED",
                "relevant_passage_ids": ["p2", "invented-id"],
                "missing_information": "",
            },
            passages,
        )

        self.assertEqual(coverage, "FULLY_COVERED")
        self.assertEqual([p.passage_id for p in relevant], ["p2"])

    def test_coverage_without_valid_evidence_is_downgraded(self):
        coverage, relevant, _ = validate_coverage(
            {
                "coverage": "FULLY_COVERED",
                "relevant_passage_ids": ["unknown"],
                "missing_information": "",
            },
            [PDFPassage("p1", "notes.pdf", 1, "A passage.")],
        )

        self.assertEqual(coverage, "NOT_COVERED")
        self.assertEqual(relevant, [])

    def test_structured_response_parser_accepts_json_fence(self):
        self.assertEqual(
            parse_json_response('```json\n{"coverage": "NOT_COVERED"}\n```'),
            {"coverage": "NOT_COVERED"},
        )

    def test_fully_covered_answer_uses_evidence_from_multiple_pages(self):
        responses = iter([
            '{"coverage":"FULLY_COVERED","relevant_passage_ids":["p1","p2"],'
            '"answer":"Light energy supports the process described across both passages.",'
            '"simple_explanation":"The PDF says light helps the process happen.",'
            '"missing_information":""}',
        ])
        prompts = []

        result, sources = answer_pdf_question(
            "Explain how light supports photosynthesis.",
            {
                "biology.pdf": (
                    "[Page 1]\nPhotosynthesis uses light energy.\n"
                    "[Page 2]\nIt converts water and carbon dioxide into glucose."
                )
            },
            lambda prompt: prompts.append(prompt) or next(responses),
        )

        self.assertIn("🟢 Fully covered by PDF", result)
        self.assertIn("biology.pdf, page 1", result)
        self.assertIn("biology.pdf, page 2", result)
        self.assertEqual([source.page_number for source in sources], [1, 2])
        self.assertEqual(len(prompts), 1)

    def test_direct_question_returns_pdf_answer_and_page_reference(self):
        responses = iter([
            """{"coverage":"FULLY_COVERED","relevant_passage_ids":["p1"],"answer":"The nucleus contains the cell's genetic material.","simple_explanation":"The PDF identifies the nucleus as the place containing it.","missing_information":""}""",
        ])

        result, sources = answer_pdf_question(
            "What does the nucleus contain?",
            {"biology.pdf": "[Page 5]\nThe nucleus contains the cell's genetic material."},
            lambda _prompt: next(responses),
        )

        self.assertIn("The nucleus contains the cell's genetic material.", result)
        self.assertIn("biology.pdf, page 5", result)
        self.assertEqual([source.page_number for source in sources], [5])

    def test_partial_answer_identifies_missing_information(self):
        responses = iter([
            '{"coverage":"PARTIALLY_COVERED","relevant_passage_ids":["p1"],'
            '"answer":"The PDF says light energy starts the process.",'
            '"simple_explanation":"Light is described as the starting energy.",'
            '"missing_information":"The PDF does not describe the later stages."}',
        ])

        result, _ = answer_pdf_question(
            "Explain every stage of photosynthesis.",
            {"biology.pdf": "[Page 2]\nLight energy starts photosynthesis."},
            lambda _prompt: next(responses),
        )

        self.assertIn("🟡 Partially covered by PDF", result)
        self.assertIn("The PDF does not describe the later stages.", result)

    def test_uncovered_questions_never_trigger_answer_generation(self):
        cases = (
            "What is the capital of France?",
            "How does quantum computing work?",
            "Give an example of a process not described here.",
        )
        for question in cases:
            with self.subTest(question=question):
                calls = []

                def generate(prompt):
                    calls.append(prompt)
                    return (
                        '{"coverage":"NOT_COVERED","relevant_passage_ids":[],'
                        '"missing_information":""}'
                    )

                result, _ = answer_pdf_question(
                    question,
                    {"biology.pdf": "[Page 1]\nPhotosynthesis uses light energy."},
                    generate,
                )

                self.assertIn(NOT_COVERED_MESSAGE, result)
                self.assertEqual(len(calls), 1)

    def test_no_pdf_returns_warning_without_calling_model(self):
        calls = []

        result, sources = answer_pdf_question(
            "Explain photosynthesis.", {}, lambda prompt: calls.append(prompt)
        )

        self.assertIn(NOT_COVERED_MESSAGE, result)
        self.assertEqual(calls, [])
        self.assertEqual(sources, [])


if __name__ == "__main__":
    unittest.main()
