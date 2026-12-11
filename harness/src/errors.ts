/** A failure that can be rendered as an OpenAI-style JSON error response. */
export class HttpError extends Error {
  readonly status: number;
  readonly code: string;
  readonly type: string;
  readonly param?: string;

  constructor(
    status: number,
    code: string,
    message: string,
    options: { type?: string; param?: string; cause?: unknown } = {},
  ) {
    super(message, options.cause === undefined ? undefined : { cause: options.cause });
    this.name = "HttpError";
    this.status = status;
    this.code = code;
    this.type = options.type ?? defaultType(status);
    this.param = options.param;
  }

  toJSON(): Record<string, unknown> {
    return {
      error: {
        message: this.message,
        type: this.type,
        code: this.code,
        ...(this.param === undefined ? {} : { param: this.param }),
      },
    };
  }
}

function defaultType(status: number): string {
  if (status === 400) return "invalid_request_error";
  if (status === 401) return "authentication_error";
  if (status === 404) return "not_found_error";
  if (status === 413) return "invalid_request_error";
  if (status === 422) return "invalid_request_error";
  if (status === 429) return "rate_limit_error";
  if (status >= 500) return "server_error";
  return "invalid_request_error";
}

/** Malformed model-emitted tool call. Maps to HTTP 422 / `tool_parse_error`. */
export class ToolParseError extends HttpError {
  constructor(message: string, cause?: unknown) {
    super(422, "tool_parse_error", message, {
      type: "invalid_request_error",
      cause,
    });
    this.name = "ToolParseError";
  }
}

export function errorBody(err: unknown): { status: number; body: Record<string, unknown> } {
  if (err instanceof HttpError) {
    return { status: err.status, body: err.toJSON() };
  }
  const message = err instanceof Error ? err.message : String(err);
  return {
    status: 500,
    body: {
      error: {
        message,
        type: "server_error",
        code: "internal",
      },
    },
  };
}
