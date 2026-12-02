import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from ai_service import AIServiceError, GroqAIService
from groq import APIConnectionError, APIStatusError, AuthenticationError, RateLimitError
from httpx import Request, Response


def fake_client(model_ids=("test-chat-model",)):
    client = Mock()
    client.models.list.return_value.data = [
        SimpleNamespace(id=model_id) for model_id in model_ids
    ]
    return client


class GroqAIServiceTests(unittest.TestCase):
    def test_generate_validates_model_and_returns_text_and_usage(self):
        client = fake_client()
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[
                SimpleNamespace(message=SimpleNamespace(content="  Answer from Groq  "))
            ],
            usage=SimpleNamespace(prompt_tokens=12, completion_tokens=8, total_tokens=20),
        )
        service = GroqAIService(
            api_key="test-key",
            model="test-chat-model",
            client=client,
        )

        result = service.generate("Explain this source.", max_output_tokens=300)

        self.assertEqual(result.text, "Answer from Groq")
        self.assertEqual(result.prompt_tokens, 12)
        self.assertEqual(result.completion_tokens, 8)
        self.assertEqual(result.total_tokens, 20)
        client.models.list.assert_called_once()
        client.chat.completions.create.assert_called_once_with(
            model="test-chat-model",
            messages=[{"role": "user", "content": "Explain this source."}],
            max_completion_tokens=300,
        )

    def test_unsupported_model_fails_before_generation(self):
        client = fake_client(model_ids=("active-model",))
        service = GroqAIService(
            api_key="test-key",
            model="retired-model",
            client=client,
        )

        with self.assertRaisesRegex(AIServiceError, "not currently available"):
            service.generate("Hello")

        client.chat.completions.create.assert_not_called()

    def test_missing_api_key_is_reported_without_creating_client(self):
        with self.assertRaisesRegex(AIServiceError, "GROQ_API_KEY"):
            GroqAIService(api_key="", model="test-chat-model")

    def test_missing_or_template_model_is_reported(self):
        for model in ("", "your_supported_groq_model"):
            with self.subTest(model=model):
                with self.assertRaisesRegex(AIServiceError, "Set GROQ_MODEL"):
                    GroqAIService(
                        api_key="test-key",
                        model=model,
                        client=fake_client(),
                    )

    def test_empty_model_response_is_reported(self):
        client = fake_client()
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="  "))],
            usage=None,
        )
        service = GroqAIService(
            api_key="test-key",
            model="test-chat-model",
            client=client,
        )

        with self.assertRaisesRegex(AIServiceError, "empty response"):
            service.generate("Hello")

    def test_authentication_failure_has_friendly_message_without_credentials(self):
        client = fake_client()
        response = Response(401, request=Request("GET", "https://api.groq.com"))
        client.models.list.side_effect = AuthenticationError(
            "sensitive provider message",
            response=response,
            body=None,
        )
        service = GroqAIService(
            api_key="private-test-key",
            model="test-chat-model",
            client=client,
        )

        with self.assertRaisesRegex(AIServiceError, "Groq rejected the API key") as caught:
            service.generate("Hello")

        self.assertNotIn("private-test-key", str(caught.exception))
        self.assertNotIn("sensitive provider message", str(caught.exception))

    def test_connection_failure_is_retried_then_succeeds(self):
        client = fake_client()
        client.chat.completions.create.side_effect = [
            APIConnectionError(request=Request("POST", "https://api.groq.com")),
            SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="Recovered"))],
                usage=None,
            ),
        ]
        service = GroqAIService(
            api_key="test-key",
            model="test-chat-model",
            client=client,
        )

        with patch("ai_service.time.sleep") as sleep:
            result = service.generate("Hello")

        self.assertEqual(result.text, "Recovered")
        self.assertEqual(client.chat.completions.create.call_count, 2)
        sleep.assert_called_once()

    def test_rate_limit_has_clear_friendly_message(self):
        response = Response(429, request=Request("POST", "https://api.groq.com"))
        error = RateLimitError("provider details", response=response, body=None)

        friendly = GroqAIService._friendly_error(error)

        self.assertIn("Groq rate limit reached", str(friendly))
        self.assertNotIn("provider details", str(friendly))

    def test_rate_limit_is_retried_when_provider_suggests_immediate_retry(self):
        client = fake_client()
        rate_response = Response(
            429,
            headers={"retry-after": "0"},
            request=Request("POST", "https://api.groq.com"),
        )
        client.chat.completions.create.side_effect = [
            RateLimitError("provider details", response=rate_response, body=None),
            SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="Recovered"))],
                usage=None,
            ),
        ]
        service = GroqAIService(
            api_key="test-key",
            model="test-chat-model",
            client=client,
        )

        with patch("ai_service.time.sleep") as sleep:
            result = service.generate("Hello")

        self.assertEqual(result.text, "Recovered")
        self.assertEqual(client.chat.completions.create.call_count, 2)
        sleep.assert_called_once_with(0)

    def test_server_error_has_friendly_message(self):
        response = Response(503, request=Request("POST", "https://api.groq.com"))
        error = APIStatusError("provider details", response=response, body=None)

        friendly = GroqAIService._friendly_error(error)

        self.assertIn("temporarily unavailable", str(friendly))
        self.assertNotIn("provider details", str(friendly))


if __name__ == "__main__":
    unittest.main()
