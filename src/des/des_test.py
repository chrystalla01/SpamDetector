from src.des.email_classifier import classify_email

email_input = """Subject: URGENT: You’ve Been Selected! Claim Your Reward Now 🚨

Dear User,

Congratulations! You’ve been selected to receive $10,000 in Bitcoin as part of our exclusive loyalty giveaway.

To claim your reward, simply send a small verification payment of 0.01 BTC to the address below:

1A2b3C4d5E6f7G8h9I0jKLmnopQRstuVW

This is a limited-time offer and will expire in 24 hours. Don’t miss this once-in-a-lifetime opportunity!

✅ Verified
🌐 Secure
💸 Instant Rewards

Click here to confirm your transaction and unlock your prize!

Sincerely,
Crypto Bonus Team
support@bitcoinpromo.biz
"""

print(classify_email(email_input, k=3, voting_mechanism='hard', knora_version='u'))