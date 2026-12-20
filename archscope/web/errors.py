"""Request failures the user can act on, each with its HTTP status."""


class BadRequestError(Exception):
    """The request names something that does not exist or has the wrong shape (400)."""


class NotFoundError(Exception):
    """No such page, file or record (404)."""


class ConflictError(Exception):
    """The request is valid but not allowed right now (409)."""


class ForbiddenError(Exception):
    """The request needs a key it did not send (403)."""
