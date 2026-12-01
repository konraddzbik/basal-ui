"""HTTP errors with stable UI message codes."""


class CodedError(Exception):
    """An application error whose HTTP response includes a UI message code."""

    def __init__(self, status: int, code: str, detail: str, **params):
        super().__init__(detail)
        self.status = status
        self.code = code
        self.detail = detail
        self.params = params
