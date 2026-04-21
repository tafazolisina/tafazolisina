classdef ReferenceBibtexAgent
    %REFERENCEBIBTEXAGENT Thin agent wrapper for reference parsing.
    %   This class wraps refs2bibtex to provide a simple "agent-like" API:
    %       agent = ReferenceBibtexAgent;
    %       agent.buildBibtex(refs, "library.bib");
    %
    %   The generated .bib file can be imported directly into Zotero.

    methods
        function entries = buildBibtex(~, references, outputBibFile)
            %BUILDBIBTEX Parse references and write a BibTeX file.
            if nargin < 3 || strlength(string(outputBibFile)) == 0
                outputBibFile = "library.bib";
            end
            entries = refs2bibtex(references, outputBibFile);
        end
    end

    methods (Static)
        function entries = run(references, outputBibFile)
            %RUN Convenience static entrypoint.
            if nargin < 2 || strlength(string(outputBibFile)) == 0
                outputBibFile = "library.bib";
            end
            entries = refs2bibtex(references, outputBibFile);
        end
    end
end
