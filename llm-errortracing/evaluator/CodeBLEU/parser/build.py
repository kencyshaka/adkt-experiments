# Copyright (c) Microsoft Corporation. 
# Licensed under the MIT license.
import tree_sitter_java as tsjava
from tree_sitter import Language, Parser
JAVA_LANGUAGE = Language(tsjava.language())
parser = Parser(JAVA_LANGUAGE)

Language.build_library(
  # Store the library in the `build` directory
  'my-languages.so',

  # Include one or more languages
  [
    'tree-sitter-go',
    'tree-sitter-javascript',
    'tree-sitter-python',
    'tree-sitter-php',
    'tree-sitter-java',
    'tree-sitter-ruby',
    'tree-sitter-c-sharp',
  ]
)

