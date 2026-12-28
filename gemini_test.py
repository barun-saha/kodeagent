import os

import litellm

msg = litellm.completion(
    model='gemini/gemini-3.5-flash-lite',
    messages=[{'role': 'user', 'content': 'hi'}],
    drop_params=True,
)
print(msg.choices[0].message.content)
