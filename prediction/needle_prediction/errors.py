class PredictionError(Exception):
    def __init__(self, code, message='', *, status='NOT_READY', details=None):
        self.code = code
        self.message = message or code
        self.status = status
        self.details = details or []
        super().__init__(self.message)

    def as_dict(self):
        return dict(status=self.status, code=self.code, message=self.message, details=self.details)
