{
  flake-parts,
  ...
}@inputs:
flake-parts.lib.mkFlake { inherit inputs; } {
  imports = [
    ./base.nix
  ];

  perSystem =
    {
      pkgs,
      craneLib,
      system,
      ...
    }:
    {
      _module.args.pkgs = import inputs.nixpkgs {
        inherit system;
        config.allowUnfree = true;
      };

      packages = rec {
        default = laminis;
        laminis = pkgs.callPackage ./pkgs/laminis.nix { inherit craneLib; };
      };
    };
}
