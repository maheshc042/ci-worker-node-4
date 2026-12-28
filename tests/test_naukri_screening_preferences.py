import unittest

from naukri_agent.config import AgentConfig
from naukri_agent.core.answers import AnswerEngine
from naukri_agent.core.models import ScreeningQuestion
from naukri_agent.naukri.screening import resolve_naukri_question


class TestNaukriPreferences(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg = AgentConfig.load()
        cls.engines = [
            AnswerEngine(list(cfg.answers.items()), profile_answers=p.answers,
                         experience=cfg.experience_for(p), job_screening_answers=p.job_screening_answers)
            for p in cfg.profiles[:2]
        ]

    def check(self, text, expected, location="", options=("Yes", "No")):
        q = ScreeningQuestion(text=text, kind="radio", options=list(options))
        for engine in self.engines:
            with self.subTest(prompt=text, location=location):
                result = resolve_naukri_question(engine, q, "reco-test", location)
                self.assertEqual(result.value if result else None, expected)

    def test_contract_duration_is_not_experience(self):
        self.check("Are you willing to sign a 5 year bond?", "Yes")
        self.check("Are you comfortable with a 6 month contract?", "Yes")
        self.check("Are you open to contract-to-hire?", "Yes")
        self.check("Are you willing to pay a bond penalty?", None)
        self.check("Do you have at least 5 years of experience in Python?", "No")

    def test_current_authorization(self):
        self.check("Do you have Canadian work authorization?", "No")
        self.check("Are you authorized to work in Spain?", "No", "Bengaluru")
        self.check("Are you authorized to work in India?", "Yes")
        self.check("Do you have work authorization for Canada?", "No")
        self.check("Can you work in Canada without visa sponsorship?", "No")
        self.check("Are you authorized to work in this country?", None)

    def test_permit_and_sponsorship(self):
        self.check("Do you require visa sponsorship for Canada?", "Yes")
        self.check("Do you require US visa sponsorship?", "Yes")
        self.check("Will you need employer sponsorship?", "Yes", "Dubai")
        self.check("Would need a work permit to work in location of application?", "Yes", "London")
        self.check("Do you need a work permit?", "No", "Hyderabad")
        self.check("Will you need employer sponsorship?", None, "Remote, Canada")
        self.check("Will you need employer sponsorship?", None, "India or Canada")
        self.check("Will you need employer sponsorship?", None)

    def test_prior_form_and_acknowledgement(self):
        self.check("Have you successfully submitted the Google Form?", "No")
        self.check("Did you submit the Google Form?", "No")
        self.check("Has the Google Form been submitted?", "No")
        self.check("Have you completed the form mentioned in the JD?", "No")
        self.check("Have you submitted the Google Form? Only submissions via the Google Form will be reviewed.", "No")
        self.check("Have you completed the external form?", None, options=("Yes", "Skip"))
        self.check("Only submissions via the Google Form in JD will be reviewed. Kindly submit both.", "Yes")

    def test_job_specific_choice_wins(self):
        text = "Are you willing to sign a 5 year bond?"
        engine = AnswerEngine([], job_screening_answers={"reco-test": {text: "No"}})
        q = ScreeningQuestion(text, "radio", ["Yes", "No"])
        self.assertEqual(resolve_naukri_question(engine, q, "reco-test").value, "No")
