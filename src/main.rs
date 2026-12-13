use std::io::ErrorKind;

use md2rag::Md2RagError;

fn main() {
    if let Err(err) = md2rag::cli::run() {
        if matches!(&err, Md2RagError::Io { source, .. } if source.kind() == ErrorKind::BrokenPipe)
        {
            std::process::exit(0);
        }
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}
