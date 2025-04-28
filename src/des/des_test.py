from src.des.email_classifier import classify_email

email_input = "Hello"

print(classify_email(email_input, k=2, voting_mechanism='hard', knora_version='e'))