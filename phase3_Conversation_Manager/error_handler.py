"""
Comprehensive error handling and validation for wholesale chatbot.
"""

from dataclasses import dataclass
from typing import Optional, Callable, Any
from enum import Enum
import traceback


class ErrorSeverity(Enum):
    """Error severity levels."""
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


@dataclass
class ValidationError:
    """Validation error details."""
    field: str
    value: Any
    message: str
    severity: ErrorSeverity = ErrorSeverity.WARNING


@dataclass
class ChatbotError(Exception):
    """Chatbot-specific error with context."""
    message: str
    error_code: str
    severity: ErrorSeverity = ErrorSeverity.ERROR
    context: Optional[dict] = None
    original_exception: Optional[Exception] = None

    def __str__(self):
        return f"[{self.error_code}] {self.message}"


class ValidationRules:
    """Input validation rules."""
    
    @staticmethod
    def validate_name(name: str, min_length: int = 3, max_length: int = 100) -> Optional[ValidationError]:
        """Validate name input."""
        if not name or not name.strip():
            return ValidationError("name", name, "Name cannot be empty.")
        if len(name) < min_length:
            return ValidationError("name", name, f"Name must be at least {min_length} characters.")
        if len(name) > max_length:
            return ValidationError("name", name, f"Name cannot exceed {max_length} characters.")
        if not any(c.isalpha() for c in name):
            return ValidationError("name", name, "Name must contain at least one letter.")
        return None

    @staticmethod
    def validate_phone(phone: str) -> Optional[ValidationError]:
        """Validate phone number."""
        digits = ''.join(c for c in phone if c.isdigit())
        if len(digits) < 10:
            return ValidationError("phone", phone, "Phone number must have at least 10 digits.", ErrorSeverity.WARNING)
        if len(digits) > 15:
            return ValidationError("phone", phone, "Phone number has too many digits.", ErrorSeverity.WARNING)
        return None

    @staticmethod
    def validate_email(email: str) -> Optional[ValidationError]:
        """Validate email address."""
        if not email or "@" not in email:
            return ValidationError("email", email, "Invalid email format.", ErrorSeverity.WARNING)
        parts = email.split("@")
        if len(parts) != 2 or not parts[0] or not parts[1]:
            return ValidationError("email", email, "Email must have format: user@domain", ErrorSeverity.WARNING)
        if "." not in parts[1]:
            return ValidationError("email", email, "Email domain must include a dot.", ErrorSeverity.WARNING)
        return None

    @staticmethod
    def validate_address(address: str, min_length: int = 10) -> Optional[ValidationError]:
        """Validate shipping address."""
        if not address or not address.strip():
            return ValidationError("address", address, "Address cannot be empty.")
        if len(address) < min_length:
            return ValidationError("address", address, f"Address must be at least {min_length} characters.")
        if len(address) > 500:
            return ValidationError("address", address, "Address exceeds maximum length.")
        return None

    @staticmethod
    def validate_quantity(quantity: int, min_qty: int = 1, max_qty: int = 10000) -> Optional[ValidationError]:
        """Validate item quantity."""
        if quantity < min_qty:
            return ValidationError("quantity", quantity, f"Quantity must be at least {min_qty}.", ErrorSeverity.WARNING)
        if quantity > max_qty:
            return ValidationError("quantity", quantity, f"Quantity cannot exceed {max_qty}.", ErrorSeverity.WARNING)
        return None


class ErrorRecovery:
    """Error recovery strategies."""
    
    @staticmethod
    def retry_with_backoff(
        func: Callable,
        max_retries: int = 3,
        backoff_factor: float = 1.0,
        exceptions: tuple = (Exception,),
    ) -> Any:
        """Retry a function with exponential backoff."""
        import time
        
        last_exception = None
        for attempt in range(max_retries):
            try:
                return func()
            except exceptions as e:
                last_exception = e
                if attempt < max_retries - 1:
                    wait_time = backoff_factor ** attempt
                    time.sleep(wait_time)
                    continue
                else:
                    break
        
        if last_exception:
            raise ChatbotError(
                message=f"Failed after {max_retries} attempts",
                error_code="RETRY_EXHAUSTED",
                severity=ErrorSeverity.CRITICAL,
                original_exception=last_exception,
            )

    @staticmethod
    def safe_parse_json(json_str: str, default: Any = None) -> Any:
        """Safely parse JSON with fallback."""
        import json
        try:
            return json.loads(json_str)
        except Exception:
            return default

    @staticmethod
    def safe_db_operation(func: Callable, operation_name: str = "database operation") -> Any:
        """Safely execute database operation with error handling."""
        try:
            return func()
        except Exception as exc:
            raise ChatbotError(
                message=f"Database error during {operation_name}: {str(exc)}",
                error_code="DB_ERROR",
                severity=ErrorSeverity.ERROR,
                original_exception=exc,
            )


class ErrorFormatter:
    """Format errors for user presentation."""
    
    @staticmethod
    def format_validation_error(error: ValidationError) -> str:
        """Format validation error for user."""
        return error.message

    @staticmethod
    def format_system_error(error: ChatbotError) -> str:
        """Format system error for user."""
        if error.severity == ErrorSeverity.CRITICAL:
            return "I'm experiencing technical difficulties. Please try again later or contact support."
        elif error.severity == ErrorSeverity.ERROR:
            return f"I encountered an issue: {error.message}. Please try again."
        else:
            return error.message

    @staticmethod
    def format_for_logging(error: Exception, context: Optional[dict] = None) -> str:
        """Format error for logging."""
        tb = traceback.format_exc()
        context_str = f"\nContext: {context}" if context else ""
        return f"{str(error)}{context_str}\n{tb}"
