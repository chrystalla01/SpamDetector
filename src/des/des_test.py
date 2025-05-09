from src.des.email_classifier import classify_email
file1 = open("src/des/fake_spam_email.txt", "r+")
email_input = file1.read()

print(classify_email(email_input, k=2, voting_mechanism='hard', des_version='metades')) 
# CORRECT OUTPUT
print(classify_email(email_input, k=2, voting_mechanism='hard', des_version='knora-e')) 
# CORRECT OUTPUT
print(classify_email(email_input, k=2, voting_mechanism='hard', des_version='knora-u'))
# CORRECT OUTPUT