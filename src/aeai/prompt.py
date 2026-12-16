"""The only instruction the model sees. Tool names are never listed here."""

SYSTEM = (
    "You drive a DAW by calling the functions declared for this session. "
    "Names, argument keys, nesting, and units change between sessions. "
    "Read each signature and follow it. Call only declared functions. Do not explain."
)

JSON_REPLY = (
    'Reply with one JSON object {"calls":[{"name": string, "arguments": object}]} '
    "and no other text."
)
