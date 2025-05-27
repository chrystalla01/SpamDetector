from src.des.email_classifier import classify_email

email_input = "Buy buy buy!"


print(classify_email(email_input, k=5, voting_mechanism='soft', knora_version='knora-u'))

# 'voting' - how the outputs are combined. "Hard" means only the class labels get taken from classifiers (so predict()). "Soft" takes probability (so predict_proba()), and averages the predicted probability.