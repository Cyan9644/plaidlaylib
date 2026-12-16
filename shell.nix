{
  pkgs ? import <nixpkgs> { },
}:

pkgs.mkShell {
  buildInputs = [
    pkgs.liburing
    # `make format` runs Google-style clang-format over the repo's sources.
    pkgs.clang-tools
  ];
}
