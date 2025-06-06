import sys
from spam_detector.des.email_classifier import classify_email
import os
import faiss
import threadpoolctl
threadpoolctl.threadpool_limits(limits=1)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '0'  # show all TF logs

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

file1 = open("src/des/fake_spam_email.txt", "r+")
email_input = file1.read()

import threadpoolctl, pprint
pprint.pp(threadpoolctl.threadpool_info())

# try:
#    #print(classify_email(email_input, k=5, voting_mechanism='hard', des_version='metades')) 
#    result = classify_email(email_input, k=5, voting_mechanism='hard', des_version='metades')
#    print("[DEBUG] classify_email returned:", result)

# except Exception as e:
#     print("[ERROR] Exception caught:", e)
#     import traceback
#     traceback.print_exc()
#     sys.exit(1)

#print(classify_email(email_input, k=5, voting_mechanism='hard', des_version='metades')) 
#CORRECT OUTPUT
print(classify_email([email_input], k=2, voting_mechanism='hard', des_version='knora-e')) 
#CORRECT OUTPUT
#print(classify_email(email_input, k=2, voting_mechanism='hard', des_version='knora-u'))
#CORRECT OUTPUT
#print(classify_email(email_input, k=3, voting_mechanism='hard', des_version='knora-bi'))
#CORRECT OUTPUT



