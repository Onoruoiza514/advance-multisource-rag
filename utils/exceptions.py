import sys
import traceback

class CustomException(Exception):
    def __init__(self, error_message: str, error_detail: sys):
        self.error_message = self._format_error(error_message, error_detail)
        super().__init__(self.error_message)

    def _format_error(self, error_message, error_detail):
        _, _, exc_tb = error_detail.exc_info()
        file_name = exc_tb.tb_frame.f_code.co_filename
        line_number = exc_tb.tb_lineno

        return (
            f"Error in file [{file_name}] "
            f"at line [{line_number}] "
            f"with message: {error_message}"
        )
