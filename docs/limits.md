# Limits

- Notion is read only.
- Notes are not created from Notion pages on their own; `sync-notion` must be run by hand.
- The question is redacted before it is saved, logged or sent to the model. `checkpoints.sqlite` files written before this change can still hold questions as typed. Treat the data volume as sensitive.
- Redaction covers emails, phone numbers and API-key patterns. It does not cover every kind of personal data.
- The model must support tool calling. A model that does not will stop the run with a logged error.
- A note can hold text that tries to give the agent orders. The agent is told to ignore it and the evals test this, but a model can still be fooled. No tag is changed without your approval.
